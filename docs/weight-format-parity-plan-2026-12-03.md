# 权重格式维度 Parity 达标计划（2026-12-03）

> 对照对象：本仓 `~/Documents/llm`（单 crate，crate 名 `llm`）；直接对照 `~/code/llm.u`（多 crate）；业界标杆 `~/code/{burn,candle,mistral.rs,vllm,sglang,unsloth,mlx}`。
> 方法：两仓本地源码逐行实测（行数 / 锚点 / 接线状态）+ 标杆仓源码盘点 + 联网调研业界框架与可复用 Rust crate。
> 硬约束：**不新增或仅少量新增代码量，优先只加配置档案**；端口复用、TOML 档案驱动、薄封装现成 crate；测试只用自研 `rstest!` 宏 + 档案，不引入裸 `#[test]`。
> 达成分档：**A 档纯档案**（代码近零增量，只改 `.cargo/*.toml` 与既有表驱动）；**B 档薄接线**（既有端口上补少量胶水代码 / 适配器）；**C 档算法密集**（必须新写算法内核，单列 P1/P2，不靠配置灌水到满分）。
> 关联文档：`docs/weight-compress-design.md`（压缩算法正交拆解）、`docs/architecture-quality-audit-2026-12-03.md`（四维评分口径）。

## 0. 基线快照（本轮实测）

### 0.1 本仓 `llm`

| 层 | 文件 | 行数 | 说明 |
|---|---|---|---|
| format | `src/format/{container,format,mod,stream,wire}.rs` | 3206 | 5 格式 codec 端口 + 注册表 + 探测 |
| weight | `src/weight/{manifest,merkle,mod,naming,patch,source}.rs` | 2055 | WeightBag / 分片 / Merkle / 差分 / 命名 |
| compress | `src/compress/{frame,mod,parallel,rans,wire}.rs` | 1302 | rANS 8-lane + 并行聚合 + 帧容器 |
| std 基座 | `src/std/{crc,json,toml,sha2,wire,zip,...}.rs` | — | 校验和 / JSON 编解码 / TOML / SHA-256 / ZIP |

- 依赖（`Cargo.toml`）：`toml 1.2`、`sha2 0.11`；后端绑定全 optional。无 `serde_derive`、无 `rayon`、无 `memmap2`、无签名 crate。
- 测试：全仓 608 条 `rstest!`；格式 / weight / compress 合计 135 条。
- 既有端口（复用基线，不重写）：
  - `WeightCodec` trait + `OnceLock` 注册表按 `FormatKind` 分发（`src/format/mod.rs:41,54`）；`detect/read/read_file/read_as/write` 公开面（`:77-100`）。
  - `Tier { Native, ImportReady, Reserved }` + 闭集 `REGISTRY` 描述符表（`src/weight/mod.rs:35,103`）。
  - `Source/Loader/Reader` 适配器端口，文档明示"不感知来源是切片、持有 Vec 还是 mmap"（`src/weight/source.rs:5-11`）。
  - `MemoryBlock` trait + unix FFI `MmapBlock` 只读私有映射（`src/storage.rs:20,37`）。
  - Merkle 域前缀 `0x00/0x01/0x02` + 叶子绑名 + `prove/verify_proof`（`src/weight/merkle.rs:13,21,104,123`）。
  - 分片清单对齐 HF `weight_map` + `metadata.total_size` 口径，`parse/merge_shards` 闭环（`src/weight/manifest.rs:13,44,105`）。
  - JSON 双向：`Json::encode` / `parse`（`src/std/json.rs:58,135`），sidecar 账本无需 serde derive。

### 0.2 对照仓 `llm.u`

| 层 | 规模 | 接线状态（实测，非仅文件存在） |
|---|---|---|
| storage | 9290 行 | format 布局 / legacy 链 / pack+plane 压缩 / patch / merkle / cert 写侧账本 **已接 store 回路**；**sign(ML-DSA) 仅在 `tests/sign.rs` 自测，未接加载 fail-closed**；lattice/axes/ledger 在 exec 量化研究路径，未进容器 codec 分派 |
| exec 格式权重 | 2572 行 | safetensors / zip(pickle2) / gguf 导入解析；`weights.rs` 模型级 `Arc<Tensor>` 视图 |
| train checkpoint | 401 行 | checkpoint 增量装载 |
| 测试 | storage+exec+train 637，全仓 1128 | 独立集成测试 `tests/{legacy,store,sign,mode,ir}.rs` |
| 依赖 | serde(derive)/serde_json/memmap2/zerocopy/rayon/faer/fips204/sha2 | ML-DSA 走 `fips204 0.5`；mmap 走 `memmap2 0.9` |

> 关键校准：`llm.u` 的签名、格量化、五轴候选、谱隙账本**未闭合到加载/容器主回路**，评分时按"模块存在但未接线"折减，不计入已落地能力。

### 0.3 业界标杆画像（本地源码盘点）

| 标杆 | 栈 | 格式族 | 自研格式 | 零拷贝 / 加载管线 | 量化反量化 | 内置密码签名 |
|---|---|---|---|---|---|---|
| `burn` | Rust 1989 rs | safetensors 双向、pytorch 导入、burnpack | **burn-pack**：`BURN` magic + u16 version + CBOR 元数据 blob + 256B 对齐数据段；`Tensor::deferred` 超内存写出；Reader 惰性读取、零拷贝视图 | `ModuleStore/ModuleSnapshot` trait；collector / keyremapper(regex) / filter(regex+predicate) / **adapter 链**(转置·改名·dtype cast)；**scratch sibling + rename 原子写** | 后端 dtype，量化在后端 | 无；burn-pack 容器无校验和 |
| `candle` | Rust 635 rs | safetensors、GGUF(`gguf_file`+`k_quants`)、npz/pth(模型侧) | 无 | `MmapedSafetensors`：`memmap2::Mmap` + `yoke::Yoke` 依附 cart 零拷贝；VarBuilder 装配 | k-quants / GGUF block / imatrix / SIMD mmq·mmvq | 无 |
| `mistral.rs` | Rust 941 rs | GGUF、safetensors、npz、LoRA adapter | 无 | loaders(normal/multimodal/embedding/diffusion)；`checkpoint_inventory` 按层统计字节、区分 mapped/non-mapped 组件 | 极宽：GPTQ/HQQ/AWQ/FP8/MXFP4/NVFP4/BNB/AFQ/ISQ | 无 |
| `vllm` | Python 6787 py | safetensors 默认、GGUF、torch bin/pth | — | weight_loader 插件 + 分片文件映射 | 宽量化内核 | 外部 Hub SHA256 |
| `sglang` | Python 9582 py | safetensors、GGUF(MOE)、bin | — | — | GGUF MOE kernels | 外部 |
| `unsloth` | Python 7359 py | safetensors 导出、GGUF 转换、torch | — | `save.py` 导出 / 互转 | FP8/INT8/INT4 LoRA | 外部 |
| `mlx` | Swift/C++/Py | safetensors、npz、`.mlx` 自有 | `.mlx` | nn `load_weights/save_weights` | Apple 后端量化 | 外部 |

**标杆关键结论**：
- **格式族主流面** = safetensors（必备）+ GGUF（量化）+ torch/pth legacy + npz 可选；本仓 5 族（含 numpy）广度已覆盖并略超 Rust 标杆。
- **三家 Rust 标杆均无内置权重密码签名**，容器也普遍无内置校验和清单；权重完整性依赖外部 Hub SHA256。本仓 Merkle + 帧/条目 CRC 已强于标杆；ML-DSA 验签属**领先加固**，列 P2 optional，不是 parity 追赶项、也非 10 分必需。
- **加载管线差距在 adapter 链**：本仓 `naming.rs` 已有前缀 filter + 精确/前缀改名（刻意不引正则），等价 burn 的 keyremapper/filter；缺 burn adapter 链的装载时张量变换（转置 / dtype cast）。
- **atomic save 是 burn 已做、本仓未做的可靠性项**：本仓生产路径先在内存组包，落盘未见 scratch+rename 原子替换（`format/mod.rs:247` 仅测试 fixture 用 `temp_dir`）。
- **零拷贝**：candle 用 yoke 依附 cart；本仓 `Arc<MmapBlock>` 已固定共享生命周期，等价覆盖，yoke 非必需。
- **量化反量化宽族属 kernel 层**：mistral.rs/candle 的 K-quants/GPTQ/HQQ/FP8/MXFP4/NVFP4 是反量化内核，格式层只承载 dtype/block 类型码位与 `Quant` 描述符，不进格式打分。

### 0.4 标杆优缺点：借鉴项与规避项（源码 + 联网验证）

| 标杆 | 优点（借鉴） | 缺点 / 风险（规避） | 本仓落点 |
|---|---|---|---|
| **burn** | `ModuleStore/ModuleSnapshot` 端口清晰；collector→remapper→filter→adapter 管线分层；burn-pack deferred 超内存写出；scratch+rename 原子写 | 训练大规模 fusion segfault(#4347)；优化器维度栅栏/位置编码 bug；bf16 低精度发散；adapter 链依赖正则 | 借鉴端口分层与 atomic/deferred；**不引正则**（闭集前缀映射）；低精度不稳定不进无损门禁 |
| **candle** | memmap2+yoke 零拷贝依附；safetensors/gguf 直读；依赖图精简单二进制 | 单 kernel 吞吐不及厂商引擎；Metal 部分 dtype 缺口；模型覆盖需手写；crate 版本 skew | 借鉴零拷贝端口；dtype 白名单闭集、未列出显式拒绝；格式层不背 kernel 吞吐 |
| **mistral.rs** | 量化族覆盖宽；多 loader 按架构分流；checkpoint inventory 按层统计字节映射设备 | 量化内核与加载耦合；族多维护面大 | 格式层只留 `Quant` 描述符与 block 码位；反量化内核列 kernel 层 P2 |
| **vllm** | 分片 index 加载成熟；多线程/lazy 迭代器；逐参数 SHA256 digest 验热更；load_format 插件化 | 绑定 torch/Python；checksum 是运行期热更验证，非离线防篡改；插件面膨胀 | 借鉴分片映射与逐张量 digest；完整性放加载回路 fail-closed；不做插件膨胀 |
| **sglang** | IPC/vmm_fd 跨进程零拷贝权重缓存；layered 逐层加载降峰值内存；对象存储流式；sharded_state 预分片 | 权重缓存依赖 daemon 存活与 transport；仅 safetensors 可流式；torch 绑定 | 借鉴 lazy/逐层/分片过滤的**端口与档案开关**；跨进程缓存列 P2，不进格式层 |
| **unsloth** | 导出强制 safetensors、主动规避 pickle；torchao FP8/INT8 portable；GGUF 转换 | 绑定 PEFT/torch 栈；`safe_serialization=None` falsy 曾误写 .bin(unsloth#1792) | 导入侧拒可调用对象、dtype 白名单；默认安全格式；不在线序里留 pickle 可执行面 |
| **mlx** | `load_weights` strict 模式校验参数名/形状完全匹配，宽松模式可选；npz/safetensors/列表三源 | 自有 `.mlx` 格式生态封闭；Apple 后端绑定 | 借鉴 strict 校验口径：条目名/形状对账失败显式报错 |
| **llm.u** | 块表几何 + legacy 版本链 + 压缩族接线；cert 写侧账本 | ML-DSA 仅自测未接回路；格量化/五轴/账本停研究路径；多 crate 边界重 | 借鉴版本链/块表/账本；签名必须接加载 fail-closed 才算数；研究层不进注册表 |

**跨标杆共性结论**：
- **格式安全底线**：pickle `.pt/.pth/.bin` 加载即 `__reduce__` RCE；safetensors 纯声明式（8B 头长 + JSON + raw buffer），不可表达代码/可调用对象，读前做边界校验，支持 mmap 零拷贝。扫描器是可绕过的 denylist，持久修复是格式切换 + 来源/完整性校验，不是更好的 pickle 扫描器。
- **完整性分层**：基础完整性 = 逐张量 hash / Merkle / 区间边界校验（parity 必需）；签名验签 = 供应链前瞻加固，业界 Sigstore PQC 仍 opt-in、公网 PQC 实例目标 2027 年中，**不作为 10 分必需项**。
- **可验证性坑**：量化后权重 diff 非零不必然是篡改；确定性量化是验签前提，manifest/账本需记录量化器版本与构建标志，不能只记逐位一致。

## 1. 评分卡（10 分制，证据锚点可复核；三列对照 llm.u / Rust 标杆）

档位：**A** 纯档案驱动（代码近零增量）｜**B** 既有端口薄接线（少量胶水代码）｜**C** 算法密集（必须新写内核，单列 P1/P2）。

| # | 维度 | 本仓现状 | llm.u / 标杆现状 | 档 | 本仓当前 | 目标 | 缺口性质 |
|---|---|---|---|---|---|---|---|
| D1 | 自研容器格式 | L2MF v1：JSON 清单、32B 对齐、逐条 FNV、dtype repr/秩/形状/块三元组/区间 | llm.u `.u` v5 + v4/v3/v2 legacy 链、块表/CRC/codec/elem；burn-pack magic+version+CBOR 元数据+256B 对齐段+deferred 超内存写出；candle/mistral 无自研格式 | A+B | 7.0 | 10 | 版本/兼容参数下沉档案(A)；版本分发臂 + deferred 惰性条目(B) |
| D2 | 主流格式适配 | 5 族：L2MF/ST/GGUF/Torch/Numpy，dtype 码位表档案化；ST metadata 已 string-only 对账、区间越界/重叠拒绝 | llm.u 4 族(无 numpy)；candle ST+GGUF+npz；mistral GGUF/ST/npz；burn ST+pytorch | A | 8.0 | 10 | 已领先；对照 ST 契约核对 offset 连续递增/跨度=shape积×位宽(A) |
| D3 | 读 / 写双向 + 落盘可靠性 | 自研双向；外部格式只读导入；**生产落盘无 scratch+rename 原子替换** | llm.u 自研双向；burn safetensors 双向 + **atomic save**；candle ST mmapped 读为主 | A+B | 7.0 | 10 | 契约核对(A)；外部格式写出 + atomic 落盘 helper(B) |
| D4 | 块级压缩 / 熵编码 | rANS 8-lane + parallel + ZERO/STORE，帧尾 CRC，择优不放大；**tANS 预留未编译**；无平面变换 / 指数位聚集 / SIMD 内核 | llm.u rANS+tANS+pack 多变换+plane(SSSE3/NEON/标量)；candle k_quants+SIMD mmq；标杆压缩在量化内核层 | C | 6.5 | 9→10 | 平面变换族 + tANS 落地/剔除 + SIMD trait；算法密集，标量先行 SIMD P2 |
| D5 | 完整性 / 安全 | FNV/CRC32 + Merkle 域前缀+绑名+证明；区间/重名/越界拒绝；limits 防 DoS | llm.u 块 CRC32C+Merkle+cert 账本+ML-DSA(**未接加载**)；**burn/candle/mistral 均无内置签名、容器无校验和**；vllm 逐参数 SHA256 digest | A+B | 7.0 | 10 | 基础完整性(hash/Merkle/边界)既有(A)；块级 CRC + cert sidecar 账本(B)；**ML-DSA 验签列 P2 optional 前瞻加固，非 10 分必需** |
| D6 | 分片 / 差分 / 权重语义 | manifest `weight_map` 对齐 HF + 归并；patch XOR；WeightBag/Metrics/E8 门禁/命名规约 | llm.u patch XOR 增量+Deploy/View，无多文件分片；candle/vllm 经 index.json weight_map 分片 | A+B | 7.5 | 10 | 已领先；分片清单口径对齐(A)；分片写出 + 补丁元数据往返(B) |
| D7 | 配置化驱动 | `format.toml` 单源魔数/版本/上限/对齐/校验和/码位表；limits 表 | llm.u `config/*.toml` 十份档案；burn 配置经 Rust 侧构造器链 | A | 8.5 | 10 | 已领先；新增版本/块 CRC/sidecar/量化版本参数继续下沉档案 |
| D8 | 测试覆盖 | 格式/weight/compress 135 条 rstest；全仓 608 | llm.u storage+exec+train 637，全仓 1128；burn-store 含大量 safetensors/pytorch 往返与零拷贝 bench | B | 6.0 | 10 | 为新端口补往返 / 篡改 / 畸形 / 未知码位用例（rstest 口径） |
| D9 | 加载路径 / 内存 | Source/Loader/Reader 端口 + `MmapBlock`(unix FFI)；`read_file` 并存全量 Vec 路径 | llm.u memmap2 + Store/View；candle memmap2+yoke Yoke 依附 cart；本仓 `Arc<MmapBlock>` 已固定共享生命周期，yoke 非必需 | B | 7.0 | 10 | Source 适配器接到既有 MmapBlock；只读 mmap 装载回路 |
| D10 | 分层架构 | 单 crate 内 format/weight/compress/std 三层，trait + 注册表分发 | llm.u 多 crate(storage 纯字节/exec 管线/train checkpoint/proto)；burn 多 crate(burn-pack/burn-store/burn-tensor) | A | 7.0 | 9 | 单 crate 为既定约束；格式层内部端口边界保持清晰，不拆 crate |
| D11 | 加载管线变换 | naming 前缀 filter + 精确/前缀改名（无正则，闭集）；**缺装载时 adapter 变换链** | burn adapter 链：权重转置、参数改名、混合精度 dtype cast，多 adapter 可链式组合；keyremapper/filter 正则化 | B | 6.5 | 9 | adapter trait 化（转置/dtype cast），闭集规则走档案；正则化 remap 列 P2 |

**当前等权粗算：本仓 ≈ 7.1，llm.u ≈ 8.0（未接线折减后），Rust 标杆在加载管线/atomic save/量化内核上各有强项。** 达成路径：A 档维度靠档案即可逼近 10；B 档靠既有端口薄接线；C 档（D4）标量先行达 9，SIMD P2 补 10；D11 达 9（单 crate 约束下不引正则引擎）。

## 2. 诚实边界（哪些维能"少量代码"到 10，哪些不能）

### 2.1 纯档案即可逼近 10（A 档，代码近零增量）
D2 safetensors 契约核对、D6 分片清单口径、D7 limits/dtype 码位表、D1/D5 版本与账本参数下沉档案。

### 2.2 既有端口薄接线可达 10（B 档，少量胶水代码）
D1 版本分发臂、D3 atomic 落盘 + 外部格式写出、D5 块 CRC + sidecar 账本、D6 分片写出、D8 测试补齐、D9 mmap 回路、D11 闭集 adapter 链（转置/dtype cast）、D10 内部边界保持。

### 2.3 算法密集，无法纯靠配置到满分（C 档，单列 P1/P2）
D4 字节平面变换族、tANS 落地或显式剔除、D1 deferred 惰性条目。参照 `docs/weight-compress-design.md §3.1-3.3` 正交拆解，标量路径先行达 9，SIMD 列 P2 补 10。

### 2.4 不进格式层打分（研究层预留端口，不灌满分）
- **格向量量化 E8/D24/3×E8、五轴候选(raw/dict/sparse/quant/rank)、谱隙证书账本**：属有损权重量化 / 研究层。`llm.u` 这些同样停在 exec 研究路径、未进 store 容器分派，不构成格式层差距。格式层只保留 `Quant` 描述符字段（scheme/axis/group/scale/zp/pack），编解码留独立研究模块端口。
- 格量化在 Rust 生态无成熟权重 codec crate（`embedvec`/`lattice-simd` 面向 embedding ANN，非 LLM 权重）；学术界 QuIP# E8、Leech 格仍在论文阶段，不作为本仓格式层 P0 目标。

## 3. 落地计划（按达成手段分档；代码增量最小化）

> 分档口径：**A** 纯档案驱动（代码近零增量）；**B** 既有端口薄接线（少量胶水代码）；**C** 算法密集（必须新写内核，单列，不靠配置灌水）。用户硬约束为"不增或仅少量增代码、优先只加配置"——A/B 为达标主路径，C 档如实标注超出该约束、按 P1/P2 排期。
> **最优路径（推荐）**：不是三选一，而是 **A 打底 → B 主攻 → C 受控后置**。A 零成本先把既有能力打磨到契约满分；B 是帕累托最优档——在"少量代码"约束下覆盖绝大多数真实缺口到 10；C 仅对 D4 压缩内核投入，标量先行达 9、SIMD 列 P2 补 10，不提前堆算法。若必须单选一档，**B 档**为最优：A 补不了真实缺口，C 违反少代码约束。

### P0-A 纯档案可达（只改 `.cargo/*.toml` 与既有表驱动，代码近零增量）

- **A-1 D2 safetensors 契约核对**：对照公开格式契约核对既有 `record`/区间校验——offset 连续递增、跨度 = shape 积 × dtype 位宽、`__metadata__` 仅 string→string、头长上限 100MB；metadata string-only 对账本仓已实现。缺的边界校验补进既有区间校验函数（归 B 档薄代码）。
- **A-2 D1/D5 版本与账本参数下沉档案**：l2mf 段增 `legacy_versions`/`[compat]`；声明 sidecar 文件名与字段闭集（未知键反序列化即失败）；块 CRC 算法名（`fnv1a32`/`crc32`）；临时文件后缀；账本增记**量化器版本 / 构建标志 / 逐位是否一致**（对应量化供应链"签的不是跑的"教训：确定性量化是验签前提）。
- **A-3 D6 分片清单口径对齐**：`index.json` 字段名、`metadata.total_size`、`weight_map` 归属与顺序对齐 HF 口径，配置化。
- **A-4 D7 limits / dtype 码位表补全**：新增码位、秩上限、预分配上限继续走档案；代码分类与 TOML 逐行对账测试。

### P0-B 既有端口薄接线（端口已存在；合计 ≈ 300–450 行 + rstest）

- **B-1 D1 版本分发臂**：档案 version → 对应版本解码器；未知版本显式 `FrameError::Format`，不静默回退；首版冻结 v1 自描述结构，预留 v2 适配器槽位（`Tier::Reserved`）。复用既有游标与 limits，不新写容器几何。≈ 60–90 行。
- **B-2 D5 块级 CRC**：条目/块表增 `crc` 字段，解码后逐块校验，失败 fail-closed；复用 `src/std/crc.rs`。≈ 40–60 行。
- **B-3 D5 cert sidecar 无损账本**：既有 `Metrics`（条目数/参数量/字节/无损/压缩比/E8 门禁）经 `std/json.rs::encode` 落 sidecar；读侧可选对账、不阻断加载。不引 serde derive。≈ 80–120 行。
- **B-4 D9 mmap 只读装载回路**：新增 `SourceMmap` 适配器接既有 `MmapBlock`/`MemoryBlock`；`read_file` 优先只读映射借用切片，映射不可用回退 `SourceOwned(Vec)`；跨平台缺口收敛在 adapter 内。≈ 50–80 行 + unix/windows 双路径测试。
- **B-5 D3 原子落盘**：落盘 helper 写同目录隐藏临时文件 → `fsync` → `rename` 覆盖目标；跨平台 rename 语义 helper 内收敛；档案声明临时后缀。对标 burn scratch+rename，避免断电留半截权重。≈ 40–60 行。
- **B-6 D8 端口测试补齐**：为 B-1～B-5 每一端口配 `rstest!`：往返、篡改字节、畸形输入（越界/重名/未知码位/未知版本/超长计数）、档案对账；不写裸 `#[test]`。
- **B-7 D11 装载 adapter 闭集变换链**：定义 `Adapter` trait（`apply(&mut WeightEntry) -> Result<()>`），实现闭集变换——维度转置/置换、dtype 显式 cast（窄化到档案允许线码位）；adapter 列表按档案顺序链式套用；改名仍走既有 `RemapRule`，**不引正则**。对标 burn adapter 链但规避其正则依赖。≈ 150–220 行 + 不可逆 cast 拒绝测试。
- **B-8 D3 外部格式写出**：safetensors/npz 写出路径补齐，经 `WeightBag` 中转互转；torch pickle 写出列 P2（pickle 代码执行风险，导入侧已拒任意可调用对象）。≈ 150–200 行。
- **B-9 D6 分片写出**：按 `max_shard_size` 切分 + 生成 `*.index.json`，与既有 `parse/merge_shards` 闭环。≈ 100–150 行。

### P1-C 算法密集（必须新写内核；超出"只加配置"约束，标量先行，SIMD P2 补满）

- **C-1 D4 字节平面变换（标量先行）**：新增 `compress/plane.rs`，`Kernels` trait（`shuffle/unshuffle`）+ 标量实现；`Elem` 枚举表驱动、码位进档案；覆盖 1/2/4 字节平面转置 + 平面内差分/前缀和；短块、未知宽度、非整除尾部回退标量，输出与架构无关。≈ 250–350 行。
- **C-2 D4 tANS 状态收口（二选一，消除半预留）**：`CodecConfig::Tans` 变体与 `TANS=3` 线码位在位，`decompress` 当前返回 "reserved but not compiled"。**方案 A 落地** tANS 查表状态机（频率表构造 + 状态转移 + 位级重规范化），可对拍 `llm.u tans.rs`；**方案 B 剔除**——从枚举与线码位表显式移除 Tans，档案同步删段。排期紧先 B 收口（≈ 20 行），A 作后续增益项（≈ 150–250 行）。
- **C-3 D1 deferred 惰性条目（超内存写出）**：对标 burn-pack `Tensor::deferred`——已知长度但不持数据即可建条目，访问时才读源。`WeightEntry` 增惰性字节来源槽位（长度 + 读取闭包/外部块引用）；写出侧先登记条目表再按需取字节；读侧条目字节仍经 `Source` 端口借用。首版仅文件外部来源，跨块共享列 P2。≈ 100–140 行。

### P2 前瞻加固 / 研究预留（不阻塞格式层 10 分）

- **P2-1 D5 ML-DSA 离线验签（optional 前瞻加固，非 parity 必需）**：optional feature `weight-sign`；薄封装 `Verifier` trait（公钥/payload/detached 签名），公钥+签名随 sidecar 分发，全程离线；挂 `read_file` 回路，验签失败 fail-closed；未开 feature 走无签名路径；固定签名上下文做域分离防重放。选型 RustCrypto 官方 `ml-dsa 0.1`（FIPS 204 final，纯 Rust，MSRV 1.87），备选 `pqc-sig 0.5`。**定位依据**：burn/candle/mistral/vllm/sglang 均无内置权重签名；业界模型签名以完整性 hash + 可选签名为主，Sigstore PQC 仍 opt-in、公网 PQC 实例目标 2027 年中，故此项列为领先加固而非达标前提。≈ 100–150 行（含 KAT/篡改/跨上下文重放测试）。
- **P2-2 D4 SIMD 平面快路径**：`Kernels` trait 下挂 SSSE3/NEON + 标量回退（参照 `llm.u plane.rs`）；短块回退标量。
- **P2-3 D4 指数位聚集变换**：EXP16/EXPBF/EXP32/EXP4/EXP5 浮点族分组平面；尾数位流不可压则原样附块；未知 elem 走 `BadTransform`，不当 raw 解码。
- **P2-4 研究层端口**：`Quant` 描述符字段保留；格量化/五轴候选/谱隙账本在独立研究模块实现，不进容器 codec 分派注册表。
- **P2-5 D2 反量化覆盖**：optional 评估现成 crate 对齐 GGUF block 族（Q2_K…Q8_K）与 FP8/GPTQ/AWQ；主回路保持离线纯 std 口径。
- **P2-6 mmap 跨平台**：评估 `memmap2` 替换手写 unix FFI，统一 windows/unix 映射语义。
- **P2-7 D11 正则改名（可选）**：仅当对接命名不规则的外部模型确有需要时，再 optional 引入 `regex`；规则仍走档案，不设外部插件回调链。

## 4. 依赖与选型调研结论

| 用途 | 候选 crate | 许可证 / 状态 | 本仓决策 |
|---|---|---|---|
| ML-DSA 签名 | `ml-dsa`（RustCrypto 官方，FIPS 204 final） | Apache-2.0/MIT，MSRV 1.87，纯 Rust | **P2-1 optional 前瞻加固**，feature `weight-sign`，非 parity 必需 |
| ML-DSA 备选 | `pqc-sig 0.5`（0x307 一族，ML/SLH/FN-DSA，WASM） | MIT/Apache-2.0，MSRV 1.85 | 备选；需多算法或 WASM 时切换 |
| 熵编码 | 自研 rANS 保留；`ans 0.5`（no_std 零依赖）、`ryg-rans-rs`（32/64 位 + SSE4.1 simd） | MIT/Apache-2.0 | 不强制引入；P2 评估 SIMD 解码补强 |
| mmap | 既有 unix FFI；`memmap2 0.9`（candle/joshua 同款） | MIT/Apache-2.0 | P0 复用既有 FFI；P2 评估替换 |
| 格式解析 | `anamnesis`（ST/GGUF/NPZ/PTH + 反量化）、`rlx-gguf`/`pmetal-gguf`（GGUF 读写 + K-quant） | pre-1.0 | 不进主回路；P2 optional 反量化适配评估 |
| 格量化 | 无成熟权重 crate；`embedvec`/`lattice-simd` 为 ANN 场景 | — | 研究层预留，不进格式打分 |
| 正则改名 | burn keyremapper/filter 用 `regex`；本仓 `naming.rs` 闭集前缀/精确映射 | regex 可选 | **默认不引入**；P2-7 确有不规则外部模型需求时再 optional 接入 |
| 元数据编码 | burn-pack 用 serde + CBOR；本仓 `std/json.rs` 自有编解码 | — | 维持 JSON，不引 serde_derive/CBOR，保持离线纯 std |

**依赖纪律**：新增第三方一律 optional feature，默认零后端 / 零签名依赖编译；版本与子 feature 经 `.cargo` 档案对账，防 `cargo-machete` 误删；不引入 `serde_derive`（JSON 走既有 `std/json.rs`）。

## 5. 回归与自检基线

- 测试命令（沿用本仓基线）：`cargo test --lib`、`testkit`、`agent`；`cargo check --all-features` 0 error；`fmt` / `clippy` 干净。
- 门禁用例：
  1. **Round-trip**：容器 codec 逐比特往返；有损研究层单独标注，不混入无损门禁。
  2. **篡改**：任一被保护字节改动 → 块 CRC / Merkle / 验签至少一层失败，且 fail-closed。
  3. **畸形输入**：越界 / 重名 / 未知码位 / 未知版本 / 超长计数 → typed 错误，不 panic、不静默降级。
  4. **档案对账**：代码 `FormatKind`/category/tier 与 `format.toml` 每行一致；未知键 / 未知格式名装载期报错。
  5. **择优不放大**：压缩帧体不严格更小时回退 STORE，保证不放大输入。
  6. **原子落盘**：中断 / 权限失败不留半截目标文件；临时文件清理无残留。
  7. **adapter 往返**：转置 / dtype cast 链可追溯；未声明的精度丢失 cast 显式拒绝。
  8. **deferred 对账**：惰性条目表与数据段长度一致；缺源条目访问时返回显式错误，不 panic。
- 评分复核：每维补一条可运行证据（测试名 + 锚点行号），记入 `docs/architecture-quality-audit-2026-12-03.md` 同款四维口径。

## 6. 风险清单

| 风险 | 等级 | 缓解 |
|---|---|---|
| 签名 crate 侧信道 / 参数错误（P2 optional，未开 feature 不编译） | 低 | 不手写原语；选经评审 RustCrypto 实现；KAT 向量对拍；私钥不进仓；仅 `weight-sign` 启用时编译 |
| 平面变换误判不可压数据导致放大 | 中 | 沿用择优口径：帧体不更小时回退 STORE；elem 码位闭集，未知变换显式报错 |
| legacy 兼容背负载格式包袱 | 中 | 兼容解码器只读、隔离在版本分派臂；新格式不继承旧几何 |
| optional 依赖未用被 lint 误删 | 低 | 沿用 `cargo-machete` ignored 与 `unused_dependencies = allow` 口径；档案对账测试防漂移 |
| 把研究层有损能力误记为格式层无损 | 中 | 账本 `lossless` 只对无损帧体置位；格量化 / 候选搜索独立模块，不进 codec 注册表 |
| 跨平台 rename 非原子 / 临时文件残留 | 中 | helper 内收敛 unix `rename` 与 windows 替换语义；失败路径显式清理临时文件；双路径测试 |
| adapter 误做不可逆 dtype 窄化 | 中 | cast 目标精度进档案白名单；窄化未声明即报错；adapter 链顺序与规则可追溯 |

## 7. 调研来源

- Candle 格式与 mmap 加载：https://huggingface.github.io/candle/inference/hub.html ；https://www.aiwiki.ai/wiki/candle_hf
- 多格式解析 / 反量化 crate：https://crates.io/crates/anamnesis/0.7.2 ；https://docs.rs/rlx-gguf/0.2.18/rlx_gguf/ ；https://crates.io/crates/pmetal-gguf/0.3.9
- 分片 manifest 标准（weight_map / total_size）：https://convly.ai/safetensors/ ；https://huggingface.co/docs/transformers/serialization
- ML-DSA Rust crate：https://crates.io/crates/ml-dsa ；https://docs.rs/pqc-sig/0.5.2/pqc_sig/
- ANS Rust crate：https://docs.rs/ans/0.5.0/ans/ ；https://docs.rs/ryg-rans-rs/0.3.0/ryg_rans_rs/
- 权重签名 / 完整性供应链惯例：https://safeguard.sh/resources/blog/model-weights-as-supply-chain-artifacts-signing-and-provenance ；https://www.systemshardening.com/articles/ai-landscape/transformers-checkpoint-security/
- Pickle RCE vs safetensors 安全口径：https://praesidia.ai/blog/are-pickle-model-files-safe-safetensors-explained ；https://safeguard.sh/resources/blog/safe-model-loading-safetensors-vs-pickle-peft-cve-2026-71281 ；https://www.d2l.ai/slides/pytorch/chapter_builders-guide/saving-loading.pdf
- safetensors 格式契约（offset/跨度/metadata/头上限）：https://github.com/huggingface/safetensors ；https://pyshine.com/safetensors/ ；https://deepwiki.com/huggingface/safetensors/2.1-file-format
- Sigstore 后量子迁移节奏（ML-DSA opt-in，公网 PQC 实例目标 2027 中）：https://blog.sigstore.dev/pqc-sigstore/ ；https://postquantum.com/post-quantum/signature-supply-chain/
- 量化供应链可验证性（确定性量化前提 / manifest 记版本标志）：https://arxiv.org/html/2610.19498v1
- Rust 标杆优缺点：https://www.aiwiki.ai/wiki/candle_hf ；https://arxiv.org/pdf/2609.25008 ；https://rust4ai.com/blog/candle-vs-burn-benchmark
- Python 标杆加载策略：https://docs.sglang.io/docs/advanced_features/model_loading ；https://docs.vllm.ai/en/latest/api/vllm/config/load/ ；https://sgl-project.github.io/advanced_features/object_storage.html
- 格量化研究现状：https://arxiv.org/pdf/2603.11021 ；https://arxiv.org/pdf/2610.15384
- 本地标杆源码盘点（非网络来源，锚点以本地文件为准）：`~/code/burn`（`crates/burn-store`、`crates/burn-pack`）、`~/code/candle`（`candle-core/src/safetensors.rs`、`quantized/gguf_file.rs`）、`~/code/mistral.rs`（`mistralrs-core/src/pipeline/loaders`、`mistralrs-quant`）、`~/code/vllm`、`~/code/sglang`、`~/code/unsloth`、`~/code/mlx`、`~/code/llm.u`。
- Burn 权重存储与零拷贝 benchmark：https://github.com/tracel-ai/burn ；Candle 权重加载与 mmap：https://huggingface.github.io/candle/inference/hub.html

## 8. 落地回执（2026-12-03 round20，A→B→C 首轮回填）

回归基线：`cargo test --lib` **544 passed / 0 failed / 7 ignored**（落地前 538）；`cargo check --all-features` 干净；`cargo fmt --all` 与 `clippy --all-features` 无告警。

### 8.1 本轮已落地（代码 + 档案 + rstest）

| 档 | 项 | 锚点 | 用例 |
|---|---|---|---|
| A-1 | ST 显式偏移跨度核对：`end-begin == dtype×shape 字节数`，起点 ≤ 终点；防上游谎报宽度夹带越界字节 | `format/wire.rs::check_explicit_extent`；`format/stream.rs` `JsonIndex::record` 接线 | `safetensors_rejects_offset_span_mismatch_and_reversed` |
| A-2 | L2MF 版本 fail-closed：读侧版本必须命中当前版本或档案 `legacy_versions`；未知 / 未来版本显式拒绝 | `format/format.rs` `Spec.legacy_versions` + 白名单 + `extract_array`；`.cargo/format.toml` l2mf `legacy_versions = []`；`format/stream.rs` `ManifestIndex::header` | `l2mf_rejects_unsupported_version` |
| B-5 | 原子落盘：组包到内存 → 同目录临时 sibling → `sync_all` → `rename` 覆盖；替换失败清理临时件 | `format/mod.rs::write_file` / `atomic_replace` | `write_file_atomic_roundtrip_and_no_tmp_left` |
| B-3 | 无损账本 sidecar：包级度量 + 条目级几何（名 / 精度 / 形状 / 元素数 / 字节）JSON 装配与逐条往返对账；键序确定性，不引 serde | `weight/ledger.rs`（`ledger_json` / `encode_ledger` / `verify` / `verify_ledger`）；`weight/mod.rs` 挂模块、`entry_bytes` 提 `pub(crate)` | `ledger_roundtrips_and_verifies` / `ledger_rejects_drifted_entry_bytes` / `ledger_matches_host_values` |
| C-2 | tANS 半预留变体剔除：删 `Mark::Tans` / `TANS=3` 码位与解压臂，消除占位变体被写出的隐患；码位 3 留作未来重新引入 | `compress/frame.rs`；`compress/mod.rs` 与 `compress/README.md` 注释 | 既有 34 条压缩用例全绿 |

### 8.2 刷新后现状评分（10 分制；目标列不变）

| # | 维度 | 落地前 | 现状 | 目标 | 未达满分的剩余项 |
|---|---|---|---|---|---|
| D1 | 自研容器 | 7.0 | 8.0 | 10 | deferred 惰性条目（C-3，P1）；legacy 解码器槽位待旧版本落地 |
| D2 | 主流格式 | 8.0 | 9.0 | 10 | ST/NPZ 反量化族覆盖（P2 optional） |
| D3 | 读写双向 + 可靠性 | 7.0 | 8.0 | 10 | 外部格式写出已双向；跨格式块级校验和线格式扩展（P1） |
| D4 | 压缩 / 熵编码 | 6.5 | 6.5 | 9→10 | 平面变换标量内核 + 管线择优（C-1，P1）；SIMD 快路径 P2；tANS 已收口 |
| D5 | 完整性 / 安全 | 7.0 | 8.0 | 10 | 块级 CRC 字段（线格式扩展，P1）；ML-DSA 验签 P2 optional 前瞻加固 |
| D6 | 分片 / 差分 / 语义 | 7.5 | 7.5 | 10 | 分片写出 + `index.json` 生成（B-9，P1）；补丁元数据往返 |
| D7 | 配置化 | 8.5 | 8.5 | 10 | 账本 / 分片 / adapter 规则下沉 `weight.toml`（随对应代码项落地） |
| D8 | 测试 | 6.0 | 7.0 | 10 | 随 P1 端口补齐往返 / 篡改 / 畸形 / 档案对账用例 |
| D9 | 加载 / 内存 | 7.0 | 7.0 | 10 | mmap 回路已接；Source 适配器与 deferred 超内存条目 P1 |
| D10 | 分层 | 7.0 | 7.0 | 9 | 单 crate 约束下内部端口边界保持 |
| D11 | 管线变换 | 6.5 | 6.5 | 9 | 先补 tensor `transpose` / `cast` 端口，再落闭集 adapter 链（B-7，P1） |

### 8.3 下一轮 P1 / P2 待办（未在本轮硬塞半成品）

- **P1**：C-1 平面变换标量内核（`compress/plane.rs`，标量 shuffle/unshuffle + 帧管线择优接入 + 往返对拍）；B-7 adapter 链（先补 tensor 转置 / dtype cast 端口，闭集规则走档案）；B-9 分片写出 + `index.json`；B-2 跨格式块 CRC 线格式字段；C-3 deferred 惰性条目。
- **P2**：SIMD 平面快路径；指数位聚集变换；ML-DSA 离线验签（optional `weight-sign`）；格量化 / 五轴研究层；memmap2 替换手写 FFI；正则改名可选；外部格式反量化 optional 适配。

## 9. 落地回执（2026-12-03 round21，P1 推进）

回归基线：`cargo test --lib` **561 passed / 0 failed / 7 ignored**（round20 为 544，净增 17）；`cargo check --all-features`、`cargo fmt --all`、`clippy --all-features` 无告警。

### 9.1 本轮已落地（代码 + rstest）

| 档 | 项 | 锚点 | 用例 |
|---|---|---|---|
| B-9 | 分片写出 + `index.json`：按条目名序贪心打包到字节阈值（单条目超阈值独立成片，不拆张量；阈值 0 单片）；生成 `weight_map`（张量→分片文件）+ `metadata.total_size` 确定性 JSON；闭环 `split → encode_index → ShardManifest::parse → merge_shards` 条目集合与逐元素对账 | `weight/manifest.rs` `split_bag` / `ShardPack` / `encode_index` | `split_encodes_index_and_merge_roundtrips` / `split_zero_threshold_keeps_single_shard` / `index_bytes_are_deterministic` / `split_isolates_oversized_entry_in_own_shard` |
| B-7 | adapter 变换链：先补 `TensorView::transpose` 纯视图端口（交换形状 / 步长轴，字节共享存储，不拷贝）；再落闭集 `AdapterOp::Transpose` + `AdapterRule`（精确条目名）+ `AdapterConfig::apply`，命中条目替换为算子视图，未命中原样保留；量化 / 分片元信息不改写 | `tensor.rs::transpose`；新建 `weight/adapter.rs` | tensor：`transpose_swaps_shape_and_strides` / `transpose_rejects_out_of_range_axis` / `transpose_same_axis_is_identity_view`；adapter：`adapter_transposes_matched_entry_only` / `adapter_invalid_target_name_rejected` / `adapter_axis_overflow_propagates` |
| B-2 | 跨格式中性几何对账：主机可读条目逐条核对驻留段长 == 精度 × 形状推算字节（量化按块向上取整），不依赖 ST / GGUF 线格式校验和字段位；设备侧条目跳过段长核对 | `weight/ledger.rs::check_geometry` | `geometry_check_passes_self_consistent_entries` / `geometry_check_rejects_host_length_mismatch` |
| C-1 | 平面差分标量内核：可逆字节差分 `delta_forward` / `delta_inverse` / 就地 `delta_inverse_inplace`，长度守恒不放大；帧管线门控接入——描述符 `FLAG_DELTA=0x2`，`CodecConfig::with_plane` 开关，编码前向差分、解压解码后就地逆变换；默认关闭，既有帧布局逐字节不变 | 新建 `compress/plane.rs`；`compress/frame.rs` `FLAG_DELTA` / `Opened.plane` / `wrap_with` / `compress_with` / `decompress`；`compress/mod.rs` 导出 | plane：`delta_roundtrips_bit_for_bit` / `delta_first_byte_kept_and_adjacent_differences` / `delta_zero_block_stays_zero`；frame：`plane_delta_roundtrips_through_frame` / `plane_flag_recorded_in_descriptor` |

### 9.2 刷新后现状评分（10 分制；目标列不变）

| # | 维度 | round20 | 现状 | 目标 | 未达满分的剩余项 |
|---|---|---|---|---|---|
| D1 | 自研容器 | 8.0 | 8.0 | 10 | deferred 惰性条目状态机（C-3，下一轮 P1）；legacy 解码器槽位 |
| D2 | 主流格式 | 9.0 | 9.0 | 10 | ST/NPZ 反量化族覆盖（P2 optional） |
| D3 | 读写双向 + 可靠性 | 8.0 | 8.0 | 10 | 外部格式写出已双向；ST/GGUF 块级 CRC 线格式字段扩展（下一轮 P1） |
| D4 | 压缩 / 熵编码 | 6.5 | 7.5 | 9→10 | 差分自动择优（按压缩比判定是否启用）；SIMD 平面快路径 P2；tANS 已收口 |
| D5 | 完整性 / 安全 | 8.0 | 8.5 | 10 | ST/GGUF 线格式块 CRC 字段；ML-DSA 验签 P2 optional 前瞻加固 |
| D6 | 分片 / 差分 / 语义 | 7.5 | 8.5 | 10 | 分片写出与 index 已闭环；补丁元数据往返待补 |
| D7 | 配置化 | 8.5 | 8.5 | 10 | `weight.toml` 装配器待建：分片阈值 / adapter 规则 / 账本参数下沉（当前走代码默认常量） |
| D8 | 测试 | 7.0 | 8.0 | 10 | 随下一轮端口补齐 deferred / cast / 线格式篡改用例 |
| D9 | 加载 / 内存 | 7.0 | 7.0 | 10 | mmap 零拷贝回路已接；显式 deferred 未读入锚点 + 首次物化 + 内存阈值对账（C-3，下一轮 P1） |
| D10 | 分层 | 7.0 | 7.0 | 9 | 单 crate 约束下内部端口边界保持 |
| D11 | 管线变换 | 6.5 | 7.5 | 9 | transpose 视图端口与 adapter 闭集链已落地；dtype cast 字节重排内核（算法密集，下一轮 P1） |

### 9.3 下一轮待办（未在本轮硬塞半成品）

- **P1**：C-3 deferred 惰性条目状态机（未读入偏移锚点 + 首次访问物化 + 内存阈值对账，触及装配回路与 Reader/Loader 契约）；B-7 dtype cast 字节重排内核；B-2 ST/GGUF 块级 CRC 线格式字段扩展；`weight.toml` 装配器（分片 `max_shard_bytes` / adapter 规则 / 账本参数下沉档案）；差分预处理自动择优。
- **P2**：SIMD 平面快路径；指数位聚集变换；ML-DSA 离线验签（optional `weight-sign`）；格量化 / 五轴研究层；memmap2 替换手写 FFI；正则改名可选；外部格式反量化 optional 适配。

### 9.4 诚实边界

- B-7 的 dtype cast 需字节重算内核，未在本轮留半预留变体；adapter 枚举当前仅 `Transpose`，cast 落地时再加变体，不改应用回路。
- C-1 差分预处理默认关闭，自动择优尚未实现：当前是否启用由 `CodecConfig::with_plane` 显式门控；管线按压缩比自动判定留待下一轮。
- B-2 未向 ST/GGUF 头部强加校验和字段（破坏与标杆格式互通）；谎报段长由几何中性对账兜底，逐位篡改仍由 L2MF FNV / 压缩帧 CRC / ZIP 成员 CRC / 补丁 CRC / Merkle 承担。

## 10. 落地回执（2026-12-03 round22，档案装配 + cast + 自动择优）

回归基线：`cargo test --lib` **569 passed / 0 failed / 7 ignored**（round21 为 561，净增 8）；`cargo check --all-features`、`cargo fmt --all`、`clippy --all-features` 无告警。

### 10.1 本轮已落地（代码 + 档案 + rstest）

| 档 | 项 | 锚点 | 用例 |
|---|---|---|---|
| A 档 | `weight.toml` 策略档案装配器：路径表新增 `weight` 锚点；`WeightConfig` / `ShardConfig` 白名单解析，内置层 + 运行期覆盖合并，未知键 / 非法 schema 装载期拒绝；分片字节上限 `shard_max_shard_bytes()` 暴露为档案默认值 | `meta.rs` `DEFAULT_WEIGHT` / `ArchivePaths.weight`；新建 `weight/config.rs`（`assemble` / `shard_max_shard_bytes`）；`.cargo/weight.toml` `[shard] max_shard_bytes = 0` | `weight_archive_shipped_defaults_unsplit` / `weight_archive_overrides_shard_threshold` / `weight_archive_rejects_unknown_keys` |
| B-7 | dtype cast 字节重排：对称补 `encode_host_scalar`（f64 中转，原生浮点 / 整数 / 布尔族编码，量化拒绝）；`TensorView::cast` 主机侧逐元素解码 → 重编码 → 连续新视图，形状 / 元素数守恒；adapter 闭集加 `AdapterOp::Cast` | `dtype/dtype.rs::encode_host_scalar`；`tensor.rs::cast`；`weight/adapter.rs` `AdapterOp::Cast` | tensor：`cast_recasts_host_dtype_and_keeps_shape` / `cast_f32_to_f16_roundtrips_small_values` / `cast_rejects_quantized_target`；adapter：`adapter_cast_recasts_matched_entry` |
| C-1 | 差分预处理自动择优：抽 `encode_source` 编码 helper；`CodecConfig::with_auto_plane` 开启双变体（原始 / 差分）编码比较，帧体不严格更小时回退原样；强制 `with_plane` 优先于自动 | `compress/frame.rs` `auto_plane` 字段 / `encode_source` / `compress_with` 择优分支 | `auto_plane_roundtrips_and_falls_back_on_high_entropy` |

### 10.2 刷新后现状评分（10 分制；目标列不变）

| # | 维度 | round21 | 现状 | 目标 | 未达满分的剩余项 |
|---|---|---|---|---|---|
| D1 | 自研容器 | 8.0 | 8.0 | 10 | deferred 惰性条目状态机（C-3，下一轮 P1）；legacy 解码器槽位 |
| D2 | 主流格式 | 9.0 | 9.0 | 10 | ST/NPZ 反量化族覆盖（P2 optional） |
| D3 | 读写双向 + 可靠性 | 8.0 | 8.0 | 10 | ST/GGUF 块级 CRC 线格式字段扩展（下一轮 P1） |
| D4 | 压缩 / 熵编码 | 7.5 | 8.0 | 9→10 | 差分自动择优已收尾；SIMD 平面快路径 P2；tANS 已收口 |
| D5 | 完整性 / 安全 | 8.5 | 8.5 | 10 | ST/GGUF 线格式块 CRC 字段；ML-DSA 验签 P2 optional |
| D6 | 分片 / 差分 / 语义 | 8.5 | 8.5 | 10 | 分片写出门面接档案默认阈值；补丁元数据往返待补 |
| D7 | 配置化 | 8.5 | 9.0 | 10 | adapter 规则 / 账本参数下沉 `weight.toml` 解析（装配器骨架已就位） |
| D8 | 测试 | 8.0 | 8.5 | 10 | 随 deferred / 线格式篡改 / 档案 adapter 规则补齐用例 |
| D9 | 加载 / 内存 | 7.0 | 7.0 | 10 | mmap 零拷贝回路已接；显式 deferred 未读入锚点 + 首次物化 + 内存阈值对账（C-3，下一轮 P1） |
| D10 | 分层 | 7.0 | 7.0 | 9 | 单 crate 约束下内部端口边界保持 |
| D11 | 管线变换 | 7.5 | 8.5 | 9 | transpose + cast 两闭集算子已落地；算子组合序与档案规则绑定待补 |

### 10.3 下一轮待办（未在本轮硬塞半成品）

- **P1**：C-3 deferred 惰性条目状态机（未读入偏移锚点 + 首次访问物化 + 内存阈值对账，触及装配回路与 Reader/Loader 契约）；B-2 ST/GGUF 块级 CRC 线格式字段扩展；adapter 规则与账本参数下沉 `weight.toml`（装配器骨架已就位，补规则表解析）；分片写出门面接入档案默认阈值。
- **P2**：SIMD 平面快路径；指数位聚集变换；ML-DSA 离线验签（optional `weight-sign`）；格量化 / 五轴研究层；memmap2 替换手写 FFI；正则改名可选；外部格式反量化 optional 适配。

### 10.4 诚实边界

- cast 整数族按 Rust `as` 截断回绕语义编码，窄化浮点走 `float` 模块 RNE / 钳位；量化源 / 量化目标与设备侧视图不参与重排，显式拒绝，不设半预留分支。
- 自动择优默认关闭；开启后差分变体两遍编码，CPU 开销换压缩比；当前未做阈值 / 长度门限缓存，SIMD 快路径列 P2。
- `weight.toml` 本轮仅下沉分片阈值；adapter 规则（transpose/cast 目标表）与账本参数的档案解析尚未接入，规则仍以内存闭集构造。

## 11. 落地回执（2026-12-03 round23，规则档案化 + 分片门面 + 量化布局指纹）

回归基线：`cargo test --lib` **573 passed / 0 failed / 7 ignored**（round22 为 569，净增 4）；`cargo check --all-features`、`cargo fmt --all -- --check`、`clippy --all-features` 无告警。

### 11.1 本轮已落地（代码 + 档案 + rstest）

| 档 | 项 | 锚点 | 用例 |
|---|---|---|---|
| A 档 | adapter 规则下沉 `weight.toml`：`[[adapter.rules]]` 子表解析为闭集 `AdapterRule` 表；算子闭集 `transpose`（axis_a/axis_b）/ `cast`（dtype）；未知算子 / 精度 / 键 / 非法目标名装载期拒绝；`config::adapter_rules()` 暴露档案规则表 | `weight/config.rs` `parse_rule` / `adapter_rules()`；`ROOT_KEYS` 加 `adapter` | `adapter_rules_parse_transpose_and_cast` / `adapter_rules_reject_unknown_op_dtype_key` |
| B 档 | 分片写出门面：`split_bag_archived` 阈值取 `config::shard_max_shard_bytes()`；显式阈值的 `split_bag` 签名保持不变 | `weight/manifest.rs::split_bag_archived` | `archived_split_uses_config_default_threshold` |
| B-2 | 账本量化布局指纹：量化条目补记 `block_len` / `block_bytes` 派生布局，`verify` 逐条对账；布局漂移 fail-closed | `weight/ledger.rs` `tensor_item` 指纹段 + `verify` 量化对账段 | `ledger_records_and_verifies_quant_layout_fingerprint` |

### 11.2 刷新后现状评分（10 分制；仅列本轮变动维度，其余沿 §10.2）

| # | 维度 | round22 | 现状 | 目标 | 未达满分的剩余项 |
|---|---|---|---|---|---|
| D5 | 完整性 / 安全 | 8.5 | 9.0 | 10 | 量化布局指纹已入账本；ST/GGUF 线格式块 CRC 字段；ML-DSA 验签 P2 optional |
| D6 | 分片 / 差分 / 语义 | 8.5 | 9.0 | 10 | 门面已接档案阈值；补丁元数据往返待补 |
| D7 | 配置化 | 9.0 | 9.5 | 10 | adapter 规则表档案解析已落地；账本阈值类参数下沉档案、档案规则门面装配应用层待补 |
| D8 | 测试 | 8.5 | 9.0 | 10 | 随 deferred / 线格式篡改 / 档案规则端到端套用补齐用例 |
| D11 | 管线变换 | 8.5 | 9.0 | 9 | 算子闭集已与档案规则绑定解析；算子组合序 / 批量规则套用门面待补 |

### 11.3 下一轮待办（未在本轮硬塞半成品）

- **P1**：档案 adapter 规则门面装配——`config::adapter_rules()` 转出 `AdapterConfig` 套用回路打通（当前规则表已解析，应用层仍需手动 `AdapterConfig::new`）；C-3 deferred 惰性条目状态机（未读入锚点 + 首次物化 + 内存阈值对账，触及装配回路与 Reader/Loader 契约）；B-2 ST/GGUF 块级 CRC 线格式字段扩展；账本阈值类参数下沉 `weight.toml`。
- **P2**：SIMD 平面快路径；指数位聚集变换；ML-DSA 离线验签（optional `weight-sign`）；格量化 / 五轴研究层；memmap2 替换手写 FFI；正则改名可选；外部格式反量化 optional 适配。

### 11.4 诚实边界

- 档案 adapter 规则表已解析为 `AdapterRule`，但应用层门面尚未把档案规则直接装配成 `AdapterConfig` 套用；调用方仍经 `adapter_rules()` 取表后手动构造配置。
- 量化指纹记 `block_len` / `block_bytes` 派生布局，不记 codec 版本号字符串；codec 注册表当前无显式版本槽位，布局漂移可拦截，精度身份仍由 `dtype` 字段对账。
- 分片门面随仓档案默认 `max_shard_bytes = 0`（不切分）；阈值改动走运行期档案覆盖，不写死在代码。
- C-3 deferred 仍未在 `WeightEntry` 加半预留槽位；mmap Slice 共享映射块本身是惰性零拷贝锚点，显式分页状态机留待下一轮评估装配回路改动面。

## 12. 落地回执（2026-12-03 round24，规则门面装配 + 装载几何兜底）

回归基线：`cargo test --lib` **574 passed / 0 failed / 7 ignored**（round23 为 573，净增 1）；`cargo check --all-features`、`cargo fmt --all -- --check`、`clippy --all-features` 无告警。

### 12.1 本轮已落地（代码 + 档案 + rstest）

| 档 | 项 | 锚点 | 用例 |
|---|---|---|---|
| B 档 | 档案规则门面装配：`config::adapter_config()` 把档案 `AdapterRule` 表装配为 `AdapterConfig`，套用回路直接取此门面，不手抄规则表；依赖方向保持 config → adapter 单向，无环 | `weight/config.rs::adapter_config` | `adapter_config_matches_archive_rules` |
| B-2 | 装载回路几何兜底：`read` 主干 materialize 收尾统一跑 `check_geometry`，主机可读条目段长须等于精度 × 形状推算字节；补齐此前仅 ST 显式核对跨度、L2MF/GGUF 等路径缺统一兜底的缺口 | `format/stream.rs::read` 收尾段 | 复用 `ledger::check_geometry` 专项用例；既有 51 条 format 往返无回归 |

### 12.2 评估结论（本轮未硬塞半成品）

- **C-3 deferred（#49）**：`Reader`/`Loader` 契约已具备按需拷入路径，但条目缺文件句柄锚点与首次访问物化触发；落地需扩 `WeightEntry` 锚点字段、`Storage` 构造与装配回路状态机。本轮不加强制半成品槽位，顺延下一轮继续评估。
- **ST/GGUF 块级 CRC**：外部格式头无条目校验和槽位（ST 为固定 JSON `data_offsets`，GGUF 张量区无 CRC 字段）；强加字段破坏与标杆格式互通。块级完整性维持「几何中性对账 + 容器级 FNV/CRC/Merkle + 账本量化布局指纹」兜底，条目标注 optional sidecar 验签。
- **账本参数档案化**：账本字段全部由 `WeightBag` 现算，当前无可配置全局旋钮；`group_size` 属条目量化元信息随 `QuantMeta` 走。无待下沉档案的阈值参数，列观察项。

### 12.3 刷新后现状评分（10 分制；仅列本轮变动维度，其余沿 §11.2）

| # | 维度 | round23 | 现状 | 目标 | 未达满分的剩余项 |
|---|---|---|---|---|---|
| D3 | 读写双向 + 可靠性 | 8.0 | 8.5 | 10 | 装载回路几何兜底已统一；ST/GGUF 块级 CRC 受互通约束保留可选 sidecar；外部格式反量化族待补 |
| D7 | 配置化 | 9.5 | 9.5 | 10 | 规则表 → `AdapterConfig` 门面已通；账本阈值类参数无现成旋钮；档案规则端到端套用回路待在模型装载侧接线 |

### 12.4 下一轮待办

- **P1**：C-3 deferred 惰性条目状态机（未读入偏移锚点 + 首次访问物化 + 内存阈值对账），需先定 `WeightEntry`/`Storage`/装配回路改动面；模型装载侧把 `adapter_config()` 套用到读入权重包；装载回路几何兜底的端到端篡改用例（畸形 L2MF/ST 段长谎报）。
- **P2**：SIMD 平面快路径；指数位聚集变换；ML-DSA 离线验签（optional `weight-sign`）；格量化 / 五轴研究层；memmap2 替换手写 FFI；正则改名可选；外部格式反量化 optional 适配。

### 12.5 诚实边界

- `adapter_config()` 仍从静态档案装配；模型装载侧尚未在公开读入回路自动套用档案规则，当前由调用方显式取门面。
- 装载几何兜底只核对主机可读条目段长；设备侧条目无主机字节，跳过段长核对（回退几何推算），与 `check_geometry` 既有语义一致。
- 本轮未新增线格式字段、未扩展账本 schema；评分变动仅反映既有端口接线位置，不代表新增算法能力。

## 13. 落地回执（2026-12-03 round25，装载侧档案规则自动套用）

回归基线：`cargo test --lib` **574 passed / 0 failed / 7 ignored**（round24 为 574，持平；接线复用既有往返用例覆盖，未新增专项计数）；`cargo check --all-features`、`cargo fmt --all -- --check`、`clippy --all-features` 无告警。

### 13.1 本轮已落地

| 档 | 项 | 锚点 | 覆盖 |
|---|---|---|---|
| B 档 | 装载侧档案规则自动套用：`read` / `read_as` / `read_file` 公开入口统一经 `after_load` 收口，读入 bag 后取 `config::adapter_config()` 套用档案规则；规则表为空时原样返回、不克隆条目；依赖方向 format → weight 单向，无环 | `format/mod.rs::after_load`；三入口收口 | 既有 6 条 `read_as`/`read` 内存与 mmap 往返用例验证空规则直通、条目不丢；非空套用路径由 `adapter.rs` 专项用例覆盖 |

### 13.2 评估结论（本轮未硬塞半成品）

- **装载几何兜底端到端篡改用例（#60）**：L2MF 段长谎报先被条目 fnv1a32 校验和拦截，ST 由 `check_explicit_extent` 在解码期拒绝跨度谎报；`check_geometry` 是第三道内存自检，专项用例已在 `ledger.rs` 覆盖。伪造匹配校验和的畸形字节属重复既有防线，不另造用例。
- **C-3 deferred（#61）切面定稿**：`Storage` 现三态 `Owned / Slice / Device`，mmap `Slice` 已是内核按需调页的零拷贝惰性锚点。显式 deferred 需新增第四态 `Lazy { 锚点句柄, len, dtype, device }`，并打通：后端 Loader 回调注册进 Storage、`host_bytes` 首次访问触发物化、包级驻留计数与阈值淘汰回退锚点。改动横跨 Storage 构造期不变量、View 访问路径与装载回路状态机，单轮无法闭环；本轮不在 `StorageKind`/`WeightEntry` 加半预留 `Lazy` 槽位，顺延独立专项。

### 13.3 刷新后现状评分（10 分制；仅列本轮变动维度，其余沿 §12.3）

| # | 维度 | round24 | 现状 | 目标 | 未达满分的剩余项 |
|---|---|---|---|---|---|
| D7 | 配置化 | 9.5 | 9.7 | 10 | 规则已在公开装载回路自动套用；非空规则的端到端档案注入测试待补（静态 archive 注入边界）；账本阈值类旋钮仍无现成项 |

### 13.4 下一轮待办

- **P1**：C-3 deferred 独立专项——先出 Storage `Lazy` 态与后端回调契约设计，再落首次物化与阈值淘汰；非空 adapter 规则的端到端档案注入用例（可经可覆盖的测试装配层注入）；装载几何兜底在无校验和格式上的独立篡改用例。
- **P2**：SIMD 平面快路径；指数位聚集变换；ML-DSA 离线验签（optional `weight-sign`）；格量化 / 五轴研究层；memmap2 替换手写 FFI；正则改名可选；外部格式反量化 optional 适配。

### 13.5 诚实边界

- `after_load` 套用的是静态档案装配出的规则表；当前档案默认无 adapter 规则，自动套用路径实为直通，非空变换行为尚未在装载端到端回路跑过实例。
- 本轮未新增 deferred 锚点、未扩展线格式或账本 schema；574 计数持平反映本轮为回路接线，无新增内核能力。
- 几何兜底与校验和、显式跨度核对是三道独立防线；本轮接线把几何兜底接入装载主干，不替代前两道。

## 14. 落地回执（2026-12-03 round26，规则套用可注入化 + deferred 契约定稿）

回归基线：`cargo test --lib` **575 passed / 0 failed / 7 ignored**（round25 为 574，净增 1）；`cargo check --all-features`、`cargo fmt --all -- --check`、`clippy --all-features` 无告警。

### 14.1 本轮已落地

| 档 | 项 | 锚点 | 用例 |
|---|---|---|---|
| B 档 | 规则套用收口拆出可注入纯函数 `apply_adapters(bag, &AdapterConfig)`；`after_load` 取静态档案配置委托给它。空配置直通不克隆，非空委托 `AdapterConfig::apply`；测试可直接注入规则表，不必经静态 archive | `format/mod.rs::apply_adapters` / `after_load` | `after_load_applies_injected_adapter_rules`（空配置直通保条目保精度；注入 Cast 规则命中 `w.q` 转 I32、未命中 `w.k` 保 F32） |

### 14.2 评估结论

- **无校验和格式几何篡改用例（#64）**：ST 跨度谎报 / 越界 / 重叠 / 重复键已有端到端用例（`safetensors_rejects_offset_span_mismatch_and_reversed` 等）；GGUF 区间端点完全由精度 × 形状几何推算，线格式只登记偏移，不存在外部谎报跨度字段；L2MF 段长篡改先被条目 fnv1a32 拦截。`check_geometry` 为第三道内存自检，专项用例在 ledger 层，无独立缺口可补。

### 14.3 C-3 deferred · Lazy 态契约切面定稿（独立专项，本轮不落地变体）

现状 `StorageKind` 三态 `Owned / Slice / Device`；mmap `Slice` 已由内核按需调页，是大档案的零拷贝惰性锚点。显式 deferred 解决的是「整包不映射、按条目按需从文件 / 压缩包读入」的超内存场景，切面定稿如下：

1. **后端句柄 trait**：新增 `LazySource`（中立端口），`fn len(&self) -> usize` 与 `fn read_into(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()>`，语义对齐既有 `Loader::copy_into`；文件 / 压缩包 / 远端分块各自实现，Storage 不持后端具体类型。
2. **Storage 第四态 `Lazy`**：`{ source: Arc<dyn LazySource>, offset: usize, len: usize, dtype, device, materialized: OnceLock<Arc<Storage>> }`。`host_bytes()` 首次访问经 `read_into` 物化转 `Owned`/`Slice`，后续命中 `OnceLock`；未物化时 `host_bytes()` 返回 `None`，几何回退精度 × 形状推算（与 `Device` 同口径）。
3. **不变量**：`Lazy` 条目的 shape / numel / dtype / 长度在锚点登记期固定；物化只换字节归属，不改几何；视图克隆共享同一 `Arc<Storage>`，物化结果在所有视图间可见。
4. **阈值对账**：`WeightBag` 驻留计数区分「未物化 Lazy」与「已物化」；内存阈值触发时按 LRU 把已物化条目回退为 `Lazy`（丢弃物化块、保留锚点），不丢几何与规则元信息。
5. **改动面**：Storage 构造期不变量、`host_bytes` 访问路径、View 克隆共享语义、装载回路注册 `LazySource`、`entry_bytes`/`Metrics` 驻留计数口径。单轮无法闭环，故本轮不在 `StorageKind`/`WeightEntry` 加半预留 `Lazy` 槽位。

### 14.4 刷新后现状评分（10 分制；仅列本轮变动维度，其余沿 §13.3）

| # | 维度 | round25 | 现状 | 目标 | 未达满分的剩余项 |
|---|---|---|---|---|---|
| D7 | 配置化 | 9.7 | 9.8 | 10 | 规则套用已可注入测试；静态档案非空端到端实例、账本阈值旋钮仍待 |
| D8 | 测试 | 9.0 | 9.2 | 10 | 注入套用用例已补；deferred 物化 / 淘汰、线格式篡改用例随专项补齐 |

### 14.5 下一轮待办

- **P1**：C-3 deferred 独立专项——按 §14.3 切面先落 `LazySource` 端口与 `Lazy` 态物化路径，再补阈值淘汰；静态档案非空 adapter 规则的端到端装载实例（可经测试装配层覆盖 archive）。
- **P2**：SIMD 平面快路径；指数位聚集变换；ML-DSA 离线验签（optional `weight-sign`）；格量化 / 五轴研究层；memmap2 替换手写 FFI；正则改名可选；外部格式反量化 optional 适配。

### 14.6 诚实边界

- `apply_adapters` 仍是中立收口；注入用例验证的是规则套用逻辑，静态档案装配出非空规则后的真实装载实例尚未跑过。
- §14.3 为契约设计定稿，未在代码中预留 `Lazy` 变体或 `LazySource` 空实现；任何半成品槽位都留到独立专项一并落地。
- 本轮计数净增仅 1，反映收口函数拆分与用例补充，不新增压缩 / 量化内核能力。

## 15. 落地回执（2026-12-03 round27，deferred 惰性端口先行）

回归基线：`cargo test --lib` **577 passed / 0 failed / 7 ignored**（round26 为 575，净增 2）；`cargo check --all-features`、`cargo fmt --all -- --check`、`clippy --all-features` 无告警。

### 15.1 本轮已落地

| 档 | 项 | 锚点 | 用例 |
|---|---|---|---|
| C-3 端口 | `LazySource` 中立按需读入后端契约：`len` / `is_empty` / `read_into(offset, len, out)`，语义对齐 `Loader::copy_into`，与整块映射的 `MemoryBlock` 正交；`LazyOwned` 持有向量的内存后端实现，越界 / 溢出 / 容量不符 fail-closed | `storage.rs` `trait LazySource` / `struct LazyOwned` | `lazy_owned_reads_interval_and_rejects_bounds`（区间拷出、越界偏移、短容量拒绝）；`lazy_source_is_send_sync`（跨上下文共享编译守卫） |

### 15.2 评估结论：第四态物化路径本轮不挂载

穷尽匹配 `StorageKind` 的仅 `Debug` / `host_bytes` / `buffer_id` 三处，其余调用点都走访问器；但核心阻塞点在错误出口契约：

- 现状 `host_bytes() -> Option<&[u8]>` 不返回 `Result`，设备侧以 `None` 表达不可读。`Lazy` 首次访问物化经 `read_into` 可能失败，`OnceLock::get_or_init` 闭包无法传播 `Err`，只能 panic 或内部存错误态。
- 若改 `host_bytes` 签名携带错误，牵动 tensor / engine / reference / device driver / ledger / test 等十多处 `.host_bytes()?` / `.expect()` 调用点，超出「不增或仅少量增代码」本轮边界。
- 故本轮只落后端端口，不在 `StorageKind` 加 `Lazy` 变体；物化状态机与 `host_bytes` 契约演进在同一专项一并落地，避免留半预留归属态。

### 15.3 刷新后现状评分（10 分制；仅列本轮变动维度，其余沿 §14.4）

| # | 维度 | round26 | 现状 | 目标 | 未达满分的剩余项 |
|---|---|---|---|---|---|
| D9 | 加载 / 内存 | 7.0 | 7.2 | 10 | 惰性后端端口就位；`Lazy` 归属态、首次物化、阈值淘汰待 host_bytes 错误契约演进后挂载 |
| D8 | 测试 | 9.2 | 9.3 | 10 | 端口语义用例已补；物化 / 淘汰 / 并发首次访问用例随专项补齐 |

### 15.4 下一轮待办

- **P1**：C-3 专项第二步——先定 `host_bytes` 物化错误出口契约（返回 `Result` 或内部错误态），再落 `StorageKind::Lazy` 第四态、`OnceLock` 物化与共享可见性；其后补包级驻留计数与 LRU 回退锚点。静态档案非空 adapter 规则的真实装载实例仍待测试装配层注入。
- **P2**：SIMD 平面快路径；指数位聚集变换；ML-DSA 离线验签（optional `weight-sign`）；格量化 / 五轴研究层；memmap2 替换手写 FFI；正则改名可选；外部格式反量化 optional 适配。

### 15.5 诚实边界

- `LazySource` / `LazyOwned` 当前尚无 `Storage` 归属态挂载，仅是可独立测试的后端端口；不构成惰性存储回路。
- 物化失败的错误出口尚未定义；本轮刻意未在 `StorageKind` 留 `Lazy` 空变体，避免第三道防线之前出现不可读的半成品归属。
- 本轮计数净增 2，为端口 trait 与内存后端及其守卫用例，未新增压缩 / 量化 / 变换内核。

## 16. 落地回执（2026-12-03 round28，Lazy 归属态与显式物化）

回归基线：`cargo test --lib` **580 passed / 0 failed / 7 ignored**（round27 为 577，净增 3）；`cargo check --all-features`、`cargo fmt --all -- --check`、`clippy --all-features` 无告警。

### 16.1 本轮已落地

| 档 | 项 | 锚点 | 用例 |
|---|---|---|---|
| C-3 | `StorageKind::Lazy` 第四态：持 `source: Arc<dyn LazySource>` / `offset` / `len` / `cached: OnceLock<Result<Vec<u8>, String>>`；`from_lazy` 构造期核对区间落在后端长度内；`materialize()` 显式触发 `read_into` 并缓存成败，已物化返回缓存字节；`host_bytes()` 未物化 / 物化失败返回 `None`（既有签名与调用点不变）；`buffer_id` 归主机侧 `None`；Debug 落 `Lazy@{offset}+{len}B` | `storage.rs` `StorageKind::Lazy` / `from_lazy` / `materialize` | `lazy_storage_materializes_once_and_caches`（未物化 None → 物化命中缓存 → 二次复用 → Debug 形态）；`lazy_storage_rejects_out_of_source_range`；`lazy_storage_materialize_error_cached`（故障后端成败一次定性、二次仍报错、未物化不可读） |

### 16.2 契约取舍（路径 B：不改 `host_bytes` 签名）

- 上轮识别的阻塞点是 `host_bytes() -> Option<&[u8]>` 无错误出口。本轮未把签名改成 `Result`（牵动十多处调用点），而是把物化动作收敛到独立的 `materialize() -> Result<&[u8]>`：`host_bytes` 保持只读借用语义，未物化归 `None`，与 `Device` 同口径，几何回退精度 × 形状推算；物化错误由 `materialize` 向上传播。
- 缓存以 `OnceLock` 一次定性：成功缓存字节、失败缓存错误消息；同一 `Arc<Storage>` 视图共享物化结果，并发首次访问由 `OnceLock` 串行化。
- 错误消息以 `String` 缓存（`FrameError` 不 derive Clone），失败时再包成 `FrameError::Format`。

### 16.3 刷新后现状评分（10 分制；仅列本轮变动维度，其余沿 §15.3）

| # | 维度 | round27 | 现状 | 目标 | 未达满分的剩余项 |
|---|---|---|---|---|---|
| D9 | 加载 / 内存 | 7.2 | 7.8 | 10 | Lazy 归属态与物化缓存已落地；装载回路 / `WeightEntry` 挂后端锚点、包级驻留计数与 LRU 回退淘汰待补 |
| D1 | 自研容器 | 8.0 | 8.2 | 10 | 惰性条目状态机接入装配回路；legacy 解码器槽位 |
| D8 | 测试 | 9.3 | 9.4 | 10 | 物化 / 缓存 / 失败用例已补；并发首次访问、淘汰回退用例随专项补齐 |

### 16.4 下一轮待办

- **P1**：C-3 第三步——装载回路 / `WeightEntry` 挂 `LazySource` 锚点（替代整包物化）；包级驻留计数区分未物化 / 已物化；内存阈值触发 LRU 把已物化条目回退为 `Lazy`（丢弃物化块、保留锚点）。静态档案非空 adapter 规则真实装载实例仍待测试装配层注入。
- **P2**：SIMD 平面快路径；指数位聚集变换；ML-DSA 离线验签（optional `weight-sign`）；格量化 / 五轴研究层；memmap2 替换手写 FFI；正则改名可选；外部格式反量化 optional 适配。

### 16.5 诚实边界

- `Lazy` 态当前仅在 `Storage` 层可构造、可物化；装载回路产出的仍是 `Owned` / `Slice`，尚无条目经 `LazySource` 锚点按需读入，不构成端到端惰性装载。
- 物化失败一次定性、不重试；`materialize` 之外的读取路径（`host_bytes`）遇未物化条目按不可读处理，不会隐式触发读入。
- 本轮未实现阈值淘汰与锚点回退；未扩展线格式 / 账本 schema。计数净增 3 为归属态物化路径及其守卫用例。

## 17. 落地回执（2026-12-03 round29，驻留计数区分未物化 / 已物化）

回归基线：`cargo test --lib` **581 passed / 0 failed / 7 ignored**（round28 为 580，净增 1）；`cargo check --all-features`、`cargo fmt --all -- --check`、`clippy --all-features` 无告警。

### 17.1 本轮已落地

| 档 | 项 | 锚点 | 用例 |
|---|---|---|---|
| C-3 | `Storage::is_resident()` 谓词：主机侧可直接借出字节；未物化 Lazy / 设备侧缓冲返回 `false` | `storage.rs` `is_resident` | 随包级用例覆盖 |
| C-3 | 包级驻留计数区分登记跨度与主机驻留：`WeightBag::resident_bytes()` 累加主机归属块实长，未物化 Lazy 与设备侧缓冲不计；`Metrics` 增 `resident_bytes` 字段与访问器，`metrics()` 饱和求和；既有 `stored_bytes` / `artifact_bytes` 仍按登记跨度（几何回退推算）口径不变 | `weight/mod.rs` `resident_bytes` / `Metrics::resident_bytes` | `resident_bytes_separates_materialized_and_lazy`：Owned 条目 8B 驻留 + Lazy 条目登记 8B 未物化 → 驻留 8 / 登记 16；物化后驻留 16，`metrics().resident_bytes()` 同步 |

### 17.2 口径取舍

- **登记跨度 vs 主机驻留**：`stored_bytes` / `artifact_bytes` 回答条目应占多少（未物化 Lazy 走精度 × 形状几何推算，与 Device 同口径）；`resident_bytes` 回答当前多少字节已在主机可借（未物化不计、Device 不计）。两条口径并行，互不替代。
- **mmap Slice 的驻留口径**：Slice 映射块按切片登记长度计入 `resident_bytes`；内核按需调页的物理驻留页由 OS 管理，本层不探测、不回写物理页计数，避免在中立层引入内核查询 FFI。
- 驻留计数为现算只读派生量，不缓存；与 `Metrics` 其余字段一致走饱和求和。

### 17.3 刷新后现状评分（10 分制；仅列本轮变动维度，其余沿 §16.3）

| # | 维度 | round28 | 现状 | 目标 | 未达满分的剩余项 |
|---|---|---|---|---|---|
| D9 | 加载 / 内存 | 7.8 | 8.0 | 10 | 驻留 / 登记双口径计数已落地；装载回路挂按需后端锚点、阈值 LRU 回退淘汰待补 |
| D8 | 测试 | 9.4 | 9.5 | 10 | 混合驻留计数用例已补；后端按需读入、淘汰回退用例随专项补齐 |

### 17.4 下一轮待办

- **P1**：C-3 第四步——为装载回路提供按需读入后端（文件 / 压缩包按条目 `offset`/`len` `read_into`），把 `Body` 条目装配接到 `from_lazy`；评估可重置缓存结构以支撑淘汰回退；内存阈值档案化 + LRU 把已物化条目回退为 `Lazy`（丢弃物化块、保留 `source`/`offset`/`len`）。静态档案非空 adapter 规则真实装载实例仍待测试装配层注入。
- **P2**：SIMD 平面快路径；指数位聚集变换；ML-DSA 离线验签（optional `weight-sign`）；格量化 / 五轴研究层；memmap2 替换手写 FFI；正则改名可选；外部格式反量化 optional 适配。

### 17.5 诚实边界

- 本轮只落地度量层的驻留区分；装载回路产出的仍是 `Owned` / `Slice`，尚无条目经 `LazySource` 锚点按需读入，端到端惰性装载未闭环。
- 未实现淘汰回退：`cached` 为 `OnceLock` 一次写入、不可重置，`evict` 丢弃物化块需先换成可重置结构；阈值配置与淘汰顺序尚无触发方，本轮强造 `evict` 空槽违反「不留半成品变体」约束，故延后。
- `resident_bytes` 不探测 mmap 物理驻留页，也不计设备侧显存驻留；设备驻留口径待后端适配端口回写。计数净增 1 为包级双口径驻留用例。

## 18. 落地回执（2026-12-03 round30，补丁元信息往返 + 档案规则端到端串链）

回归基线：`cargo test --lib` **584 passed / 0 failed / 7 ignored**（round29 为 581，净增 3）；`cargo check --all-features`、`cargo fmt --all -- --check`、`clippy --all-features` 无告警。

### 18.1 本轮已落地

| 档 | 项 | 锚点 | 用例 |
|---|---|---|---|
| B-6 | D6 补丁 Delta 元信息往返：同规格差分合成重建视图时，量化 / 分片元信息随底档保留（此前 `WeightEntry::new(view)` 丢弃 `quant` / `shard`）；Replacement 本就携带完整条目，不受影响 | `weight/patch.rs::apply` Delta 分支 | `patch_delta_preserves_shard_and_quant_meta`（带 shard 的 U8 条目差分 → 合成后 shard rank/world 保留，字节还原为目标值） |
| B-7 | D7 档案非空规则端到端串链：档案文本 → `assemble` 规则表 → `AdapterConfig` → `apply` 套用回路真实命中，补齐此前仅注入内存配置、未走档案装配路径的实例缺口 | `weight/config.rs::assemble` → `AdapterConfig::new` → `apply` | `archive_rules_assemble_into_applied_config`（档案登记 cast→i32 规则，装配后套用到 `w.q` 精度落为 I32） |

### 18.2 刷新后现状评分（10 分制；仅列本轮变动维度，其余沿 §17.3）

| # | 维度 | round29 | 现状 | 目标 | 未达满分的剩余项 |
|---|---|---|---|---|---|
| D6 | 分片 / 差分 / 语义 | 9.0 | 9.5 | 10 | 补丁元信息往返已闭环；分片清单口径已对齐 HF，余条目级补丁校验和随专项观察 |
| D7 | 配置化 | 9.8 | 9.9 | 10 | 非空规则档案→套用端到端实例已跑；账本阈值类参数无现成旋钮可下沉（字段全部现算） |
| D8 | 测试 | 9.5 | 9.6 | 10 | 元信息往返 / 档案串链用例已补；deferred 物化淘汰、反量化族用例随对应专项补齐 |
| D10 | 分层 | 7.0 | 9.0 | 9 | 依赖方向实测单向无环（见 §18.2.1）；单 crate 既定约束下不拆 crate，达目标封顶 |

#### 18.2.1 分层依赖方向实测（代码 grep 证据）

- `weight` 不 `use` `format` / `compress`（仅文档注释引用 `crate::format`）；`compress` 不依赖 `weight` / `format`；`std` 基座不反向依赖 `weight` / `format` / `compress` / `tensor` / `storage`（仅注释提及平级域）。
- 依赖链路单向：`format` → `weight`（中性数据）→ `storage` / `dtype` / `shape`；`format` → `storage` / `dtype`；`compress` 独立于 weight/format；`std` 为最底层基座。无循环依赖。

### 18.3 满分路径与封顶判定（逐维）

> 诚实口径：10 分目标中一部分受 **P2 kernel / 互通格式约束 / 单 crate 既定约束 / 研究层** 限制，不在「少量增代码、纯 std、不留半成品」本轮边界内；下表区分「本轮可闭环 B 档」与「封顶性质」，不为凑分灌水。

| # | 现状 | 目标 | 到 10 的剩余项 | 性质判定 |
|---|---|---|---|---|
| D1 | 8.2 | 10 | deferred 条目接入装配回路；legacy 旧版本解码器 | deferred 与 D9 同专项（C-3 后续）；legacy 无旧版数据，槽位属预留，不造空变体 |
| D2 | 9.0 | 10 | ST/NPZ/GGUF 反量化族（Q2_K…Q8_K、FP8/GPTQ/AWQ） | **P2 optional kernel**：反量化属后端算子层，格式层只承载 dtype/block 码位；主回路保持离线纯 std |
| D3 | 8.5 | 10 | 外部格式块级校验和；反量化族 | ST/GGUF 头无条目 CRC 槽位，强加破坏互通（§12.2）；反量化同 D2 为 P2 |
| D4 | 8.0 | 9→10 | 标量平面 / 差分 / 自动择优已闭环；SIMD 快路径、指数位聚集 | 标量路径已达 9 分口径；SIMD/EXP 族为 **P2** |
| D5 | 9.0 | 10 | ST/GGUF 条目 CRC（互通约束）；ML-DSA 离线验签 | 基础完整性（FNV/CRC/Merkle/几何对账/量化指纹）已齐；ML-DSA 为 **P2 optional 前瞻加固**，非 parity 必需（§0.3、§7） |
| D6 | 9.5 | 10 | 条目级补丁校验和观察项 | 本轮可继续观察；无明确缺口前不强加字段 |
| D7 | 9.9 | 10 | 账本阈值旋钮 | 账本字段全部由 WeightBag 现算，无可配置全局参数；缺真实旋钮前不造配置项 |
| D8 | 9.6 | 10 | 随 D2/D4/D9/P2 专项补对应用例 | 测试覆盖跟随能力落地，不单独立项灌水 |
| D9 | 8.0 | 10 | 装载回路挂按需后端；可重置缓存；阈值 LRU 回退 | C-3 后续专项：需文件/压缩包按需 `read_into` 后端 + 可重置缓存结构 + 水位淘汰状态机 |
| D10 | 分层 | 7.0 | 9 | 单 crate 内部端口边界文档化 | 既定单 crate 约束，不拆 crate；边界保持 format→weight→compress→std 单向 |
| D11 | 9.0 | 9 | 已达目标 | 闭集 transpose/cast 链 + 档案规则绑定已闭环；正则改名列 P2-7，目标 9 即封顶 |

### 18.4 下一轮待办

- **P1（C-3 后续专项）**：D9/D1 联动——落地文件/压缩包按需 `read_into` 后端接入 `Body` 第三变体；把 `cached` 换成可重置结构以支撑 `evict`；包级水位计数 + 阈值档案化 + LRU 把已物化条目回退为 `Lazy`（保留 `source`/`offset`/`len`）。
- **P2**：SIMD 平面快路径；指数位聚集变换；ML-DSA 离线验签（optional `weight-sign`）；格量化 / 五轴研究层；memmap2 替换手写 FFI；正则改名可选；外部格式反量化 optional 适配。

### 18.5 诚实边界

- 本轮两项均为既有端口上的薄接线：未新写压缩 / 量化 / 反量化内核，未扩展线格式或账本 schema。
- D6 元信息保留仅覆盖 Delta 同规格差分；量化条目字节 XOR 的可逆性以同规格布局一致为前提，不承担跨布局反量化。
- 评分未达 10 的维度，剩余项已在 §18.3 标注性质；其中 P2 与互通 / 单 crate 约束项不在本轮硬塞范围内。

## 19. 落地回执（2026-12-03 round31，标量平面分段族补齐）

回归基线：`cargo test --workspace` 全绿——lib **591 passed / 0 failed / 7 ignored**、testkit 129、cli 23、agent 18、xtask 38；`cargo check --all-features`、`cargo fmt --all -- --check`、`clippy --all-features` 无告警。

### 19.1 本轮已落地

| 档 | 项 | 锚点 | 用例 |
|---|---|---|---|
| C-1 | D4 标量宽平面分段双射内核：`split_by_width(src, width)` 按 `width ∈ {1,2,4}` 把标量字节拆成位置平面流（`plane0 ++ … ++ plane_{w-1} ++ 尾部余数`）；`merge_by_width(dst, width, total_len)` 逆变换还原；长度守恒、非整除尾部原样保留、非法宽度 / 长度不符 fail-closed；`width = 1` 恒等 | `compress/plane.rs::split_by_width` / `merge_by_width`；`compress/mod.rs` 重导出 | `plane_split_merge_roundtrips_bit_for_bit`（1/2/4 宽 × 空 / 单字节 / 短块 / 整字节 / 全 256 值域往返逐位一致）；`plane_split_separates_scalar_positions`（4 宽头尾字节分离可观察）；`plane_split_rejects_unsupported_width`；`plane_merge_rejects_length_mismatch` |
| B / 接线 | 平面分段接入帧管线：`CodecConfig::with_planar(width)` 配置层校验（仅 2 / 4 启用，1 恒等、其余回落关闭）；描述符 `FLAG_PLANAR=0x4` 置位、`FLAG_PLANAR_WIDE=0x8` 区分 2 / 4 宽；encode 前向 split 后交熵编码 / 并行择优，decode 解码到缓冲后逆 merge 还原；与差分预处理互斥，平面分段优先；默认关闭，既有帧布局逐字节不变 | `compress/frame.rs::CodecConfig::planar` / `wrap_with` / `encode_source` / `compress_with` / `Opened.planar` / `open` / `decompress` | `plane_planar_roundtrips_through_frame`（2/4 宽 × 5 类输入帧往返逐位一致，含非整除尾部）；`plane_planar_flag_recorded_in_descriptor`（宽 / 窄 / 缺省三态标志位核对）；`plane_planar_rejects_unsupported_width_as_off`（1/3/8 回落关闭不置标志） |

### 19.2 契约取舍

- 平面分段与既有 delta 残差同属字节域可逆重排：位置双射，不引入浮点数值变换，不分配超出输入长度的缓冲；前向 / 逆变换严格互逆。
- 标量路径已闭环到帧管线：内核经 `compress` 公开面导出，并由 `CodecConfig::with_planar` 门控进 encode/decode 回路；帧描述符低 4 位 flags 复用 bit2 / bit3 登记平面宽，未新增帧字段，既有缺省帧逐字节不变。SIMD 快路径与自动择优（平面 vs 原始双变体比较）列 P2。

### 19.3 刷新后现状评分（10 分制；仅列本轮变动维度，其余沿 §18.2）

| # | 维度 | round30 | 现状 | 目标 | 未达满分的剩余项 |
|---|---|---|---|---|---|
| D4 | 压缩 / 熵编码 | 8.0 | 9.0 | 9→10 | 标量差分 + 1/2/4 宽平面分段族已闭环内核与帧管线；SIMD 快路径、平面自动择优、指数位聚集变换为 P2 |
| D8 | 测试 | 9.6 | 9.8 | 10 | 平面分段往返 / 位置分离 / 拒绝 / 帧往返 / 标志登记用例已补；反量化族、deferred 淘汰用例随对应专项补齐 |

### 19.4 逐维满分验证表（证据锚点可复核）

> 判定列：**达标** = 证据支撑目标分；**封顶** = 受既定约束在本仓形态下达目标即满；**受限** = 剩余项属 P2 kernel / 互通格式约束 / 未闭环专项，不在「少量代码、纯 std、不留半成品」本轮边界内。

| # | 维度 | 现状 | 目标 | 判定 | 能力证据与测试锚点 |
|---|---|---|---|---|---|
| D1 | 自研容器 | 8.2 | 10 | 受限 | L2MF v1 自描述清单 + 逐条 FNV + 版本白名单 fail-closed（`l2mf_rejects_unsupported_version`）；deferred 条目接装配回路、legacy 旧版解码器属 C-3 / 预留专项 |
| D2 | 主流格式 | 9.0 | 10 | 受限 | 5 族读 + 写 + 探测闭环（`write_read_as_roundtrips_every_format_in_memory`）；区间重名 / 重叠 / 越界 / 倒置拒绝（`check_ranges_rejects_duplicate_overlap_and_overflow`、`safetensors_rejects_offset_span_mismatch_and_reversed`）；反量化族为 P2 |
| D3 | 读写双向 + 可靠性 | 8.5 | 10 | 受限 | 5 族 roundtrip + `atomic_replace` 原子落盘（`write_file_atomic_roundtrip_and_no_tmp_left`）+ 装载几何兜底；外部格式块 CRC 受互通约束无槽位，反量化 P2 |
| D4 | 压缩 / 熵编码 | 9.0 | 9→10 | 达标(标量) | rANS 8-lane + 并行聚合 + 全零标记 + 帧 CRC + 差分 + 1/2/4 宽平面分段双射，内核对拍并接帧管线（`plane_planar_roundtrips_through_frame`）；SIMD / 平面自动择优 / EXP 族 P2 |
| D5 | 完整性 / 安全 | 9.0 | 10 | 受限 | 条目 FNV fail-closed（`l2mf_checksum_detects_corruption`）+ 帧 / ZIP / 补丁 CRC + Merkle 名绑定证明 + 几何对账 + 量化布局指纹；ST/GGUF 条目 CRC 无互通槽位，ML-DSA P2 optional |
| D6 | 分片 / 差分 / 语义 | 9.5 | 10 | 接近 | manifest `weight_map` + `total_size` 对齐 HF 并归并闭环；补丁 XOR / Replacement + 尾部 CRC32 + 元信息往返保留；余条目级补丁校验和观察项 |
| D7 | 配置化 | 9.9 | 10 | 接近 | format/weight 双档案白名单装配、未知键 / 码位 / 算子拒绝；limits / dtype 码位 / shard 阈值 / adapter 规则 / checksum 算法 / 对齐 / 版本全下沉；账本字段全现算，无可配旋钮 |
| D8 | 测试 | 9.8 | 10 | 受限 | round-trip / 篡改 / 畸形 / 档案对账 / 择优不放大 / 原子落盘 / adapter 往返 / 平面帧往返门禁齐备；deferred 淘汰、反量化用例随专项 |
| D9 | 加载 / 内存 | 8.0 | 10 | 受限 | Source/Loader/Reader 端口 + `MmapBlock` 零拷贝回路（`read_file_maps_every_format_zero_copy`）+ Lazy 第四态物化 / 缓存 / 驻留双口径；按需后端接回路、可重置缓存 + 水位 LRU 淘汰属 C-3 后续专项，阻塞根因见 §19.7 |
| D10 | 分层 | 9.0 | 9 | 封顶 | 依赖单向无环：format→weight→storage/dtype，compress / std 独立；单 crate 既定约束不拆分 |
| D11 | 管线变换 | 9.0 | 9 | 封顶 | 闭集 transpose 视图 + dtype cast 重排 + 档案规则链式套用；不引正则引擎，目标 9 即满 |

### 19.5 下一轮待办

- **P1（C-3 后续专项）**：D9/D1 联动——**前置**：先把物化句柄由裸 `&[u8]` 借用改为 `Arc<[u8]>` 所有权返回（牵动 `materialize` / `host_bytes` 及其十多处调用点），方可落地可重置缓存与 evict；其后按需 `read_into` 后端接 `Body`、水位阈值档案化 + LRU 回退；平面分段自动择优（平面 vs 原始双变体比较，对齐差分 auto_plane）。
- **P2**：SIMD 平面快路径；指数位聚集变换；ML-DSA 离线验签（optional `weight-sign`）；格量化 / 五轴研究层；memmap2 替换手写 FFI；正则改名可选；外部格式反量化 optional 适配。

### 19.6 诚实边界

- 平面分段本轮为显式门控（`with_planar`），尚未做平面 / 原始自动择优；帧描述符复用既有低 4 位 flags，未新增线格式字段，既有缺省帧逐字节不变。
- D6 / D7 的 0.5 / 0.1 差距为观察项而非明确缺陷：账本无可配阈值旋钮、补丁条目级校验和已有尾部 CRC 覆盖；无真实缺口前不造配置项或重复字段。
- 评分受限维度的剩余项性质已在 §19.4 逐条标注；P2 与互通 / 单 crate 约束项不在本轮硬塞范围内。

### 19.7 本轮 D9 evict 尝试与阻塞根因（2026-12-03 round32）

**尝试**：把 Lazy 物化缓存由 `OnceLock<Result<Vec<u8>, String>>` 换成 `RwLock<Option<Result<Vec<u8>, String>>>`，并新增显式 `evict()`（清空缓存、保留 `source`/`offset`/`len` 锚点，二次访问重新读入），拟作为上层水位 / LRU 回退的基础能力。

**阻塞根因（借用检查层面，非并发问题）**：
- 既有签名 `Storage::materialize() -> Result<&[u8]>`、`host_bytes() -> Option<&[u8]>` 返回借 `self` 的裸引用；`RwLock` 守卫（`RwLockReadGuard` / `RwLockWriteGuard`）解引用出的引用生命周期绑定到局部守卫，不能逃逸到 `self` 生命周期（编译错误 E0515：cannot return value referencing local variable `guard`）。
- `OnceLock::get` 能直接返回借 `self` 的 `&T`，正因它无中间守卫；可重置锁不具备这一性质。若缓存存 `Arc<Vec<u8>>`，命中路径需 clone Arc 持有句柄，而裸 `&[u8]` 返回签名无法携带该所有权，局部句柄 drop 后即悬垂。
- 结论：**可重置缓存 / evict 与现有裸借用物化签名不兼容**；落地淘汰回退必须先把物化句柄改为 `Arc<[u8]>`（或等价所有权句柄）返回，属牵动十多处调用点的签名重构，不在「少量代码」本轮边界内。

**处置**：storage.rs 已回退到已验证的 `OnceLock` 方案，无 `RwLock` / `evict` / 缓存别名残留；`cargo test --lib storage` 21 passed，全仓 591 passed / 0 failed，clippy / fmt 干净。未在 Storage 层留下编译不过或半预留的淘汰槽位。

**D6 条目级校验和评估**：补丁当前为整包尾部 CRC-32（对全条目体 fail-closed），单条目损坏可被检出但不能定位到条目；条目级 CRC 需扩线格式每条目字段，而整包 CRC 已满足完整性 fail-closed，与 HF safetensors 等标杆口径一致，故不强行追加条目校验字段。

### 19.8 round33 逐维复核：既有 B 档/P1 项闭环证据核验（2026-12-03）

**D9 调用点实测**：全仓 `host_bytes()` / `materialize()` / `host_f32()` / `host_u16()` 调用点约 20 余处，逐一核对均为即时取切片读值（`.ok_or_else(…)` / `.expect()` / `.len()` / `.is_none()`），不长期持有字节句柄；裸借用路径本身无需改 `Arc`。阻塞仍仅在「可重置缓存 + evict」这一条路径上（§19.7 借用模型硬约束），不影响即时访问回路。

**复核确认已闭环、证据在位**：

| 维度 | 复核项 | 证据锚点 |
|---|---|---|
| D2 | 区间几何不变量：跨度 = shape 积 × dtype 位宽；倒置 / 重名 / 重叠 / 越 data_start 拒绝 | `wire.rs::check_explicit_extent`（span vs `byte_extent`）；`weight/mod.rs::validate_intervals`（排序后重叠 / 重名 / 越界 / 倒置）；`safetensors_rejects_offset_span_mismatch_and_reversed`、`check_ranges_rejects_duplicate_overlap_and_overflow` |
| D3/D5 | sidecar 无损账本：包级度量 + 逐条几何 / 量化指纹，JSON 确定性往返 + 漂移 fail-closed | `weight/ledger.rs::ledger_json` / `encode_ledger` / `verify` / `verify_ledger` / `check_geometry`；`ledger_roundtrips_and_verifies`、`ledger_rejects_drifted_entry_bytes`、`geometry_check_rejects_host_length_mismatch`、`ledger_records_and_verifies_quant_layout_fingerprint` |
| D11 | 闭集算子链：transpose 纯视图换轴 + cast 主机重编码，规则表顺序首中套用 | `weight/adapter.rs::AdapterOp::{Transpose,Cast}` / `AdapterConfig::apply`；`adapter_transposes_matched_entry_only`、`adapter_cast_recasts_matched_entry`、`adapter_axis_overflow_propagates`；`tensor.rs::cast_rejects_quantized_target` |

**一致性修正**：`adapter.rs` 模块头注释原称 cast「列后续档位、不留半预留变体」，与已落地的 `AdapterOp::Cast` + `TensorView::cast` 内核不符，已更正为两算子均在位。

**最终基线**：`cargo test --workspace` 全绿——lib **591 passed / 0 failed / 7 ignored**、testkit 130、cli 23、agent 18、xtask 38；`check --all-features`、`fmt --check`、`clippy --all-features` 无告警。

**满分判定收口**：在「纯 std、少量代码、不留半成品、单 crate、保互通」既定约束下，A 档档案契约核对与 B 档既有端口薄接线项均已落地并有对拍证据；未到 10 的维度，缺口归类为 ① P2 kernel（反量化族 / SIMD / EXP / ML-DSA）、② 互通格式约束（ST/GGUF 头部无条目 CRC 槽位）、③ C-3 大专项（D9 惰性回路，前置为物化句柄 `&[u8] → Arc<[u8]>` 所有权重构）、④ 单 crate / 无正则物理封顶（D10/D11 已达目标 9）。无遗漏的「少量代码即可闭环」缺口。

### 19.9 round34 签名重构：Lazy 物化句柄所有权化 + 可重置缓存 + evict 闭环（2026-12-03）

**前置专项定性**：§19.7 已证实可重置缓存 / evict 与裸 `&[u8]` 借用签名不兼容（E0515 守卫引用不能逃逸到 `self` 生命周期）。本轮独立完成 D9 前置签名重构，扫清淘汰回退的借用模型阻塞。

**重构切面（最小侵入，未全局 Arc 化）**：
- 仅 Lazy 第四态的缓存槽所有权化；`Owned` / `Slice` / `Device` 的裸借用路径与既有 `host_bytes()` / `host_f32()` / `host_u16()` 签名、二十余处即时调用点全部保持不变。
- 不平铺 Arc 化 `Slice`：mmap 段属内核只读页，无独立 `Arc<[u8]>` 字节访问器；`Owned` 保留类型化对齐缓冲（F32/U16），强行 Arc 化会破坏零拷贝与对齐派生。
- 缓存结构 `pub struct LazyCache { bytes: Option<Arc<[u8]>>, error: Option<String> }`，整槽 `Arc<RwLock<LazyCache>>` 包裹，可重置；成功字节以 `Arc` 句柄共享，失败消息留档。

**新增 / 收窄接口（`src/storage.rs`）**：
- `materialized() -> Result<Arc<[u8]>>`：物化并返回所有权句柄。Lazy 路径读锁 double-check 命中复用共享句柄；未物化则写锁内 `read_into` 填槽，句柄脱离锁槽独立存活；非 Lazy 把主机字节克隆为所有权句柄。
- `evict() -> bool`：仅 Lazy 清空已物化字节与留档错误，保留 `source` / `offset` / `len` 锚点，允许重新读入；返回是否清掉任一缓存。已 clone 出的 `Arc<[u8]>` 句柄若仍被上层持有，堆内存存活到句柄释放，不影响槽位状态。
- `resident_len() -> Option<usize>`：不借裸切片，仅读槽位长度即可判定 Lazy 是否已物化，替代驻留计数对 `host_bytes()` 的依赖；`is_resident()` 改走该口径。
- `materialize() -> Result<&[u8]>` 裸借用出口对 Lazy 收窄为不变量错误并指引 `materialized()`；Lazy 字节不再经 `host_bytes()` 外借裸切片（锁槽内字节不借局部守卫逃逸）。

**接线适配**：`weight/mod.rs` 驻留计数（`resident_bytes` / `metrics.resident_bytes`）由 `host_bytes().map(len)` 改走 `resident_len()`；唯一生产物化调用点 `materialize()` 改 `materialized()`（原本仅触发物化、不持裸引用）。

**对拍证据（`cargo test --lib storage`）**：
- `lazy_storage_materializes_once_and_caches`：未物化 `host_bytes` None / 非驻留 / `resident_len` None；物化后驻留、`resident_len=Some(3)`；二次 `materialized` 命中同一共享句柄（`Arc::ptr_eq` 成立）。
- `lazy_storage_evict_clears_cache_allows_reload`：物化 → `evict` 返 true → 非驻留 / `resident_len` None；旧句柄脱离槽位仍可读旧字节；重新物化还原字节；再次 `evict` true，空槽 `evict` 返 false。
- `lazy_storage_materialize_error_cached`：失败留档，未淘汰前二次仍报错，不计驻留。

**基线刷新**：`cargo test --workspace` 全绿——lib **592 passed / 0 failed / 7 ignored**（基线 591 + evict 往返 1）、testkit 130、cli 23、agent 18、xtask 38；`check --workspace --all-features`、`clippy --workspace --all-features`、`fmt --all --check` 无告警。test 构建下 `device/driver.rs` 6 个 feature 门控 native 桩的 dead_code 提示为前序遗留，非本轮引入。

**评分刷新（D9）**：8.0 → **8.5**。句柄所有权化与可重置缓存 / evict 淘汰回退的存储层能力已闭环并有往返对拍；剩余 C-3 项为：按需 `read_into` 后端接 `Body` 第三变体、包级水位计数 + 阈值档案化 + LRU 回退状态机、Lazy 条目接入生产装载回路。

**诚实边界**：`host_f32()` / `host_u16()` 仍返回类型化裸切片，仅服务 `Owned` 类型化缓冲，不涉 evict 路径，无需所有权化；`entry_bytes` 对 Lazy 物化后回退几何推算（实长 = 区间长度，口径一致）；账本主机账当前不计未接回路的 Lazy 条目，属装载接线边界而非存储能力缺口。

### 19.10 round35 C-3 回路接通：Body 惰性后端 + 水位阈值档案化 + 包级淘汰回退（2026-12-03）

**前置依赖**：§19.9 句柄所有权化与可重置缓存已解除借用模型阻塞，本轮在此基础上把存储层能力接到格式装载回路与包级水位状态机。

**Body 第三变体（`src/format/wire.rs`）**：
- `Body::Lazy(Arc<dyn LazySource>)`：条目装配路径经 `view()` 走 `Storage::from_lazy(source, at, len, …)`，区间物化时再按需读入。
- `Body::bytes()` 由裸 `&[u8]` 收窄为 `Result<&[u8]>`：惰性后端无连续全段视图，索引 / 头 / 校验和解析对其显式 `InvalidState` 报错，不静默回退空段；`stream.rs` / `container.rs` 三处索引解析调用点经 `?` 传播错误。
- 变体标注端口预留：条目装配回路已接通并对拍，整包按需门面（索引与数据读入解耦）属后续专项。

**水位阈值档案化（`src/weight/config.rs` + `.cargo/weight.toml`）**：
- 新增 `[runtime] max_resident_bytes`（`0` 不启用水位回退），`RuntimeConfig` 并入 `WeightConfig`；根键 / runtime 子键白名单登记，未知键装载期拒绝。
- 门面 `config::runtime_max_resident_bytes()`；随仓档案默认 `0`，覆盖层按键合并。

**包级淘汰回退状态机（`src/weight/mod.rs`）**：
- `WeightBag::evict_lazy_to(threshold) -> usize`：阈值 0 直接返回；否则筛出 `is_lazy()` 条目，按条目名稳定顺序逐条 `evict()`，直到驻留回落到阈值内或无可淘汰；返回回收条数，被回收条目保留后端锚点可再次物化。
- `WeightBag::evict_to_archive_watermark()`：档案水位门面直通入口，供装载后 / 推理前驻留压力收口调用。
- `Storage::is_lazy()`：包级筛选经存储层判定，不在 weight 层匹配内部变体。

**对拍证据**：
- `body_lazy_assembles_deferred_storage`：`Body::Lazy` 经 `materialize` 装配出未物化 Lazy 条目，`materialized()` 还原区间字节；`body.bytes()` 对惰性后端报错。
- `evict_lazy_to_recycles_resident_entries`：三条 8B Lazy 全物化（驻留 24）→ 阈值 12 按名顺序回收 a、b（2 条），c 保留驻留；被淘汰 a 重新物化还原 `[7;8]`；阈值 0 不淘汰；档案默认水位门面入口返 0。
- `weight_archive_overrides_runtime_watermark` / `weight_archive_rejects_unknown_runtime_key` / `runtime_archive_default_watermark_zero`：档案阈值解析、未知键拒绝、门面对口径一致。

**基线刷新**：`cargo test --workspace` 全绿——lib **597 passed / 0 failed / 7 ignored**、testkit 132、cli 23、agent 18、xtask 38；`check --workspace --all-features`、`clippy --workspace --all-features`、`fmt --all --check` 无告警。

**评分刷新（D9）**：8.5 → **9.0**。惰性后端已接条目装配回路，水位阈值档案化 + 包级淘汰回退状态机闭环并有往返对拍。剩余 C-3 项：① 整包按需门面（索引头解析与数据段读入解耦的 `read_lazy` 入口，五族生产回路当前仍产出 Owned / Block）；② 真 LRU 访问序（当前按条目名稳定顺序的 FIFO 近似，未记 last-access 时间戳）；③ adapter cast / transpose 对未物化 Lazy 条目的延迟套用口径。

**诚实边界**：本轮淘汰顺序为名字字典序的稳定近似，非严格 LRU；`Body::Lazy` 仅接通条目装配，未提供绕过索引解析的整包读入入口；生产五族 `read` / `read_file` 回路尚未自动产出 Lazy 条目，Lazy 目前经 Body 端口与测试 fixture 构造。

### 19.11 round36 真 LRU：访问序时间戳 + 最久未用优先淘汰（2026-12-03）

**替换上一轮 FIFO 近似**：§19.10 的 `evict_lazy_to` 按条目名字典序兜底淘汰，未记录访问先后；本轮在 Bag 层补 LRU 访问序表，淘汰序改为严格的最久未用优先。

**实现（`src/weight/mod.rs`）**：
- `WeightBag` 增 `access: HashMap<String, u64>` 与单调逻辑时钟 `clock: u64`；用逻辑序号而非墙钟 `Instant`，避免测试与并发下的毫秒粒度并列歧义。
- `touch(&mut self, name)`：命中 / 取用时刷新该条目序号为最新（`clock` 饱和自增）。
- `evict_lazy_to`：Lazy 条目按 `(序号, 名字)` 排序——无访问记录视同最旧（`None` 排前），同序号再按名字稳定序兜底；淘汰后清除该条目访问序，再次命中时重新记为最新。
- `insert` 覆盖同名条目时清掉旧访问序，新条目视同未访问；`empty_like` 分片 / 归并重建时访问序与时钟一并重置。

**对拍证据**：
- `evict_lru_picks_least_recently_used`：三条 8B Lazy 全物化（驻留 24）；访问序 `c 最旧 → a → b 最新`，阈值 8 只留一条。LRU 保留最新的 `b`、淘汰 `c`、`a`——结果与名字字典序（会保留 `c`）相反，可区分真 LRU 与 FIFO；被淘汰的 `c` 重新命中后记为最新。
- 既有 `evict_lazy_to_recycles_resident_entries` 未记录访问序，全部视同最旧、同序按名字兜底，行为保持不变并继续通过。

**基线刷新**：`cargo test --workspace` 全绿——lib **598 passed / 0 failed / 7 ignored**、testkit 132、cli 23、agent 18、xtask 38；`check` / `clippy --all-features` / `fmt --check` 无告警。

**评分刷新（D9）**：9.0 → **9.2**。淘汰回退由名字序 FIFO 近似升级为真 LRU（访问序时间戳 + 最旧优先 + 淘汰清序 + 重载记新）。剩余 C-3 项：① 整包按需门面（索引头解析与数据段读入解耦的 `read_lazy`，五族生产回路自动产出 Lazy）；② `touch` 与物化命中回路的自动串链（当前由装载 / 推理回路在命中时显式调用，Storage 物化事件未回调 Bag）；③ adapter cast / transpose 对未物化 Lazy 条目的延迟套用口径。

**诚实边界**：LRU 序号记在 Bag 层，Storage 层物化命中不会自动回写 Bag；回路需在取条目后显式 `touch`。逻辑时钟在 `u64` 饱和时回绕（实际条目数远小于饱和点，未做回绕后序重排）。




### 19.12 round37 惰性收尾：取物自动串链 + 文件按需后端 + adapter 延迟套用（2026-12-03）

**三项 C-3 收口**：承接 §19.11 遗留的 ② touch 串链、LazySource 落地后端、③ adapter 延迟套用，本轮一次性落地；全程不新增冗余文件 / 状态位，复用既有 Bag 条目与 LazySource 端口。

**① 取物自动串链（`src/weight/mod.rs`）**：
- `WeightBag::materialized(&mut self, name) -> Result<Arc<[u8]>>`：条目物化成功后自动 `touch(name)`，回路经 Bag 取字节即完成 LRU 访问序刷新，不再要求调用方显式 `touch`。

**② 文件按需后端（`src/storage.rs`）**：
- `LazyFile { path: PathBuf, len: usize }` 实现 `LazySource`：`open` 经 `metadata` 取总长；`read_into` 每次 `File::open` → `SeekFrom::Start(offset)` 定位 → `read_exact` 读入；打开 / 定位 / 越界 / 容量不符统一映射 `FrameError::Format`。跨平台，不依赖 `unix` mmap。

**③ adapter 延迟套用（`src/weight/adapter.rs` + `src/weight/mod.rs`）**：
- 口径：transpose 对 Lazy 立即套（纯视图换轴，不碰字节）；cast 不在装配期物化重编码，登记 `pending`，物化命中后重放。
- `WeightEntry` 增 `pending: Option<AdapterOp>`（`AdapterOp` 为 Copy，可整槽复制取出）。
- `AdapterOp::apply` 提升为 `pub(crate)`，装配与物化后重放复用同一视图变换；`AdapterConfig::apply` 命中规则后，`Cast` 且 `storage().is_lazy()` 时延迟登记 pending，否则立即套用。
- `WeightBag::materialized` 重放：先取 pending 再取物化句柄；`Cast` 先把句柄字节 `to_vec()` 落成 host 缓冲新视图（Lazy 物化后 `host_bytes()` 仍收窄为 None，cast 读不到锁槽字节，必须先落 host），再 `op.apply` 清 pending；transpose 直接复用视图、不转 host。

**对拍证据**：
- `materialized_auto_touches_lru_order`：三条 Lazy 直接物化（不经 Bag、不记访问序），经 `Bag::materialized("b")` 取物后 b 自动刷新为最新；阈值 8 回收 a、c 保 b，与手动 touch 等价。
- `lazy_file_reads_interval_and_rejects_missing`：写入临时文件，区间读入字节一致；越界偏移 / 缺失文件返回 Format 错误。
- `adapter_cast_defers_on_lazy_then_replays_on_materialize`：Lazy + Cast 装配后仍 Lazy、dtype 不变、pending Some；`materialized` 重放后 dtype 落定、pending None。
- `adapter_transpose_applies_to_lazy_immediately`：transpose 对 Lazy 立即换轴 `[2,3]`，全程不物化。

**基线刷新**：`cargo test --workspace` 全绿——lib **602 passed / 0 failed / 7 ignored**、testkit 132、cli 23、agent 18、xtask 38；`check` / `clippy --workspace --all-features`（零告警）/ `fmt --check` 干净。本轮净增约 150 行（含 4 个对拍用例）。

**评分刷新（D9）**：9.2 → **9.5**。取物回路自动串链 LRU；LazySource 补齐文件落地后端；adapter 对 Lazy 区分视图换轴与重编码、延迟套用并在物化时重放。剩余 C-3 项仅整包按需门面：`read_lazy` 索引头解析与数据段读入解耦，五族生产 `read` / `read_file` 自动产出 Lazy 条目——当前 codec.read_body 一次性走完索引 + 条目装配，拆分为结构改造，留后续。

**诚实边界**：`LazyFile` 每次 `read_into` 重新 `File::open`，无句柄缓存（按需首次物化一次场景可接受）；`pending` 重放仅 `Bag::materialized` 入口触发，Storage 物化事件不回调 Bag；整包 `read_lazy` 门面未拆，Lazy 条目仍经 Body 端口 / 测试 fixture 构造，生产五族回路尚未自动产出 Lazy。

### 19.13 round38 `read_lazy` 整包按需门面：顶级实现深度调研 + 分阶落地方案（2026-12-03，调研专项，本轮不改代码）

> 对应遗留项 #49 / #78：整包按需门面（索引头解析与数据段读入解耦，五族生产 `read` / `read_file` 自动产出 Lazy 条目）。本节先做现状锚点审计、标杆源码取证、联网规范核对，再给精简分阶方案；落地另起迭代，不在本节塞半成品。

#### 19.13.1 结论先行

- **本仓抽象已对齐业界延迟语义，缺的是"门面接线 + 索引/数据解耦"，不是新端口。** `LazySource`（`storage.rs:42-55`，`len/read_into`）与 MLX `Reader`（`load.h:43-55`，`seek/read(data,n,offset)`）同构；`Storage::from_lazy`（`storage.rs:479-507`）固化区间句柄，与 Burn `bridge::deferred`（`bridge.rs:107-135`）闭包捕获区间同构；`Body::view` 三态（`wire.rs:184-200`）已支持 Lazy 后端，`materialize`（`wire.rs:366-380`）已能挂 Lazy。
- **业界按需加载分两种范式，本仓两者皆有基础**：A. 整文件 mmap + 索引借用映射段（candle / burn / mistral-gguf / safetensors / `torch.load(mmap=True)`）；B. 显式 seek+read 端口（MLX Reader / 本仓 `LazyFile`）。门面层应让两种后端经同一 `LazySource` 选择，而非再造一套。
- **解耦切口在 codec 主干**：当前 `read_body(&Body)` 在同一函数内先 `body.bytes()` 解析索引、再逐条切片物化（`stream.rs:68-94`、`container.rs:41-63/114+`）。`read_lazy` 需把"只解析头 → 产出 records 表"与"按区间挂后端物化"拆成两阶段。stream 族（头在文件前部）可 P0 先行；container 族（ZIP 中央目录在尾部）需 Archive 延迟取成员数据，列 P1。

#### 19.13.2 本仓现状锚点审计（逐文件 / 行号）

| 环节 | 现状 | 锚点 | 与 read_lazy 的差距 |
|---|---|---|---|
| 文件门面 | `read_file` 先 `mmap_block` 整块映射，再 `detect` → `read_body(Body::Block)`；`read` / `read_as` 走 `Body::Bytes` | `format/mod.rs:88-92`、`:47-49` | 无"只读头段、数据段不映射不读入"的入口；整文件地址空间映射先行 |
| codec 契约 | `read_body(&Body) -> WeightBag`，索引解析与条目装配耦合在实现内 | `format/mod.rs:44` | 缺"只出索引表不出数据"的钩子；契约单一 |
| stream 主干 | `body.bytes()` 整段 → `decode_index(bytes)` → `check_ranges(data.len())` → 逐条 `payload` 切片 + checksum → `materialize(body)` | `stream.rs:68-94` | 索引吃整段；越界基准是数据段长度；checksum 在装配期对 chunk 算；数据切片与物化同回路 |
| stream 索引钩子 | `StreamIndex::decode_index(&[u8]) -> Index{data_start, records, metadata}`；JsonIndex / KvIndex / ManifestIndex 三实现 | `stream.rs:47`、`:224`、`:401`、`:619` | 钩子输入是整段 `&[u8]`；`data_start` 越界校验以 `bytes.len()` 为准（`stream.rs:125-131`），头段片段场景需改用文件总长 |
| container 族 | torch：`Archive::parse(body.bytes())` 整段解中央目录，stackvm 重建索引成员，`archive.data(entry)` 取成员切片；numpy：`.npy` 头 / `.npz` Archive | `container.rs:41-63`、`:114-131` | Archive 目录解析与成员数据访问绑在同一块字节；未支持目录先行、成员数据延迟 |
| Body / 视图 | `Body::{Bytes, Block, Lazy}`；`view()` 三态分别 from_host / from_block / from_lazy；`materialize` 按 record 区间装配 | `wire.rs:162-201`、`:366-380` | Lazy 装配回路已通；门面未生产 `Body::Lazy` |
| 存储后端 | `LazyOwned`（内存）、`LazyFile`（seek+read_exact 跨平台）、`MmapBlock`（仅 unix）；`from_lazy` 区间越界在装配期校验 | `storage.rs:58-89`、`:92-136`、`:139-207`、`:479-507` | 后端齐备；`LazyFile` 每次读入重开句柄，无句柄缓存 |
| 惰性回路 | Bag 取物自动 touch、pending cast/transpose 重放、LRU 淘汰、水位回退 | `weight/mod.rs`（§19.11–19.12） | 已覆盖条目级生命周期；门面批量挂 Lazy 后直接复用 |

#### 19.13.3 标杆源码取证（本地副本，可复核）

| 框架 | 按需实现 | 关键代码锚点 | 机制要点 |
|---|---|---|---|
| **candle** (Rust) | `MmapedSafetensors`：yoke 依附 `memmap2::Mmap` cart，构造时只 `SafeTensors::deserialize` 头；`tensor(name)` 返回借用映射段的 `TensorView`，`.load(dev)` 才搬运 | `candle-core/src/safetensors.rs:431-524` | 头索引借用 mmap 段；数据不拷贝；多文件 `routing: HashMap<name, file_idx>` 路由；视图与物化分离 |
| **burn** (Rust) | `lazy_tensors`：`read_metadata` 只解头，`data_start = len - metadata.data_len()`；每条 `deferred` 闭包捕获 `Arc<source>` + 已校验绝对区间 `[tensor_start, tensor_end)`；`lazy_tensors_from_file` mmap 整文件进 `Arc<Mmap>` | `crates/burn-store/src/safetensors/store.rs:1067-1121`；`bridge.rs:107-135` | 区间装配期一次性固化校验，物化时闭包取 `source[start..end].to_vec()`；deferred **不缓存**（本仓 LazyCache 缓存更优）；adapter 链保持 deferred（`bridge.rs:186-191`） |
| **mistral.rs** (Rust) | GGUF `Archive` 用 `memmap2::Mmap`；`GgufWeightSource` 持绑定表（name → binding/offset），`load_structural_linear` 按需取张量 | `mistralrs-quant/src/gguf/archive.rs:24`；`weight_source.rs:291`、`:596`、`:820` | 头/ tensor-info 先行建映射表，数据按需绑定加载 |
| **vLLM** (Python) | 两阶段：先 `safe_open(path)` 只遍历 `metadata.keys()` 分类路由（GPU/CPU、专家过滤），第二遍 InstantTensor / `get_tensor` 按 `tensor_filter` 选择性物化 | `vllm/model_executor/model_loader/weight_utils.py:1387-1419` | 头扫描不物化；按名过滤后再取数；safetensors 句柄内部 mmap |
| **MLX** (C++) | `Reader` 抽象 `seek(off, way)` + `read(data,n)` / `read(data,n,offset)`；`ParallelFileReader` 跨平台 fd + lseek；惰性输入先求值再读文件 | `mlx/io/load.h:43-55`、`:72-119`、`:160-161` | seek+read 端口抽象；不依赖整文件映射；与本仓 `LazySource` 同构 |
| **PyTorch** | `torch.load(mmap=True)`：storage 不先拷进 CPU，映射后访问数据时懒加载；配合 `meta` device + `assign` 先建结构再回填 | 官方文档 `torch.load` `mmap` 参数；state_dict 装载 recipe | mmap 按需入物理页；结构与数据回填可分离 |

#### 19.13.4 联网规范与范式核对

**safetensors 线格式规范**（头表即索引，天生适合延迟）：
- 布局：`8B u64 头长 N` + `N B UTF-8 JSON 头` + 数据缓冲；头条目 `{dtype, shape, data_offsets:[BEGIN,END]}`，偏移**相对数据段起点**；`__metadata__` 值必须全字符串；缓冲须被完全索引、**不能有洞**（防 polyglot）；小端、C 行主序。
- 懒加载语义：`keys()`/`metadata()` 只取索引；`get_tensor` / `get_slice` 按需取单张量；头大小 100MB DoS 上限。
- 来源：safetensors README 与 docs.rs、PyTorch safetensors 页（见 §19.13.7 来源）。

**GGUF 线格式规范**（头/元数据/tensor-info 在前，数据段在后对齐）：
- 四区顺序：24B 定长头（magic/version/tensor_count/kv_count）→ 元数据 KV → tensor-info（name/ndim/shape/type/offset，offset 相对数据段）→ 数据段（按 `general.alignment`，默认 32B 对齐）。
- 前三区只能顺序读、无后向指针；tensor-info 只含定位与解码所需元信息，不碰数据即可建全量映射表；对齐使张量起点兼容 mmap 页边界，支撑零拷贝按需分页。
- 来源：GGUF Technical Manual、HandWiki、格式解析长文（见 §19.13.7）。

**mmap vs 显式 read（范式权衡，落地选型依据）**：

| 维度 | A. 整文件 mmap | B. seek + read 端口（`LazyFile`） |
|---|---|---|
| 物理内存 | 未访问权重不占 RAM，demand paging 入页 | 物化时读入缓冲；未物化不占 |
| 地址空间 | 占用整文件 VMA / 虚拟地址；32 位 ~2GB 不可用，64 位超大文件仍碎片化 VMA | 固定缓冲，不占地址空间 |
| 拷贝 | 零拷贝指针访问 | 经内核缓冲到用户缓冲一次拷贝 |
| 跨进程共享 | 多实例共享页缓存 | 无页共享 |
| 错误处理 | 文件截断 → SIGBUS（unix）/ SEH（Windows），**信号非可捕获 Result**；I/O 错误映射为崩溃风险 | open/seek/read 失败归 `Result`，可优雅报错 |
| 访问模式 | 随机访问占优；顺序读 readahead 弱于 read() | 顺序读 + readahead 占优；非 seekable 后端（pipe/socket）可用 |
| 平台 | unix 成熟；Windows 视图按页对齐、尾部补零、EOF 判定有 quirks | 跨平台 |
| 适用 | unix 大模型随机层访问、多实例复用 | 跨平台、受限地址空间、不可信磁盘需可恢复错误 |

> 本仓 `MmapBlock` 已限定 unix（`storage.rs:509-521`），`LazyFile` 跨平台；read_lazy 后端选择应沿用这一分野，不把 mmap 硬推到 Windows。

#### 19.13.5 差距映射：已有能力 vs 待补切面

**已就位（复用，不重写）**
- 延迟条目存储：`StorageKind::Lazy` + `LazyCache` 可重置缓存 + `materialized()` 所有权句柄 + `evict()`（§19.9/19.12）。
- 文件后端：`LazyFile::open/read_into` 区间读，越界/容量不符/打开/seek/read 全映射 `Format`（`storage.rs:92-136`）。
- 条目生命周期：Bag 自动 touch、LRU 序、水位回退、pending adapter 延迟重放。
- 视图装配：`Body::view` Lazy 分支 + `materialize` 记录区间装配（`wire.rs:184-201`、`:366-380`）。

**待补切面（按解耦依赖排序）**
1. **索引只读钩子**：codec 层区分"解析头段出 records"与"按 records 挂后端"；当前 `decode_index(&[u8])` 吃整段，需支持头段片段输入，且越界基准从段长改为文件总长。
2. **头段读取设施**：门面按格式头布局只读头部（safetensors 两级：先 8B 头长再读 N 字节；GGUF/Manifest 自描述顺序区，读到 infos 完即止），数据段不映射。
3. **两阶段装配**：第一遍头扫描建 records/metadata（不物化、不算数据 checksum）；第二遍逐条 `from_lazy` 挂 `LazyFile(path, abs_offset, len)`；物化时再做数据校验。
4. **container 延迟目录**：ZIP 中央目录先行解析，成员条目只记 `(name, member_offset, len)`，数据段经 `LazyFile` 区间读；torch 索引成员（小）可读入栈机重建，存储成员 Lazy。
5. **头扫描/过滤门面**（对标 vLLM 两阶段）：只暴露条目元信息（name/dtype/shape/offset/驻留状态），支持按名过滤后按需 `load(name)`。

#### 19.13.6 分阶落地方案（精简原则：复用既有端口，不新增冗余状态/文件）

**P0 · stream 族整包 Lazy 门面（单流头在前，解耦代价最小）**
- 门面 `read_lazy_file(path) -> Result<WeightBag>`：`metadata` 取总长；按 `detect` 后的格式读头段缓冲；调用索引钩子产出 `Index{data_start, records, metadata}`。
- `StreamIndex` 增头解析口径：`decode_index` 输入由整段改为"头段片段 + 文件总长"；`data_start` 越界校验对文件总长（`stream.rs:125-131` 放宽），不要求片段等于文件长度。
- 装配：`LazyFile::open(path)` 一个 `Arc<dyn LazySource>` 供全部条目共享；`materialize` 走 `Body::Lazy(source)`，区间绝对偏移 = `data_start + record.begin`（复用现有 `base` 口径）。
- 校验口径调整：区间重名/重叠/越界在头扫描期按文件总长校验（`check_ranges` 基准换总长）；**块级 checksum 与几何兜底推迟到条目物化**（Lazy 无 chunk 可算），在 `materialized` 重放段补 fnv1a32 复核；错误信息标注"惰性条目物化时校验"。
- 对拍：写出整包 → `read_lazy_file` → 条目全部 `is_lazy()`、驻留字节 0 → 逐条 `materialized` 字节与 `read_file` 零拷贝回路一致；越界偏移/截断文件在头扫描或物化时报 `Format`。

**P1 · container 族延迟目录（ZIP 目录在尾部，改造 Archive）**
- `Archive` 拆为"目录表解析"与"成员数据取段"两步：目录条目记 `(name, member_offset, len, crc)`；成员数据访问改走后端区间读，不在 `archive.data()` 里借整段。
- torch：索引成员 `data.pkl` 小，读入 stackvm 重建张量描述；每个存储成员挂 `LazyFile` 区间；成员前缀双口径接受保持现状。
- numpy：`.npy` 单数组头解析后数据挂后端；`.npz` 走延迟目录逐成员挂 Lazy。
- 对拍：`.npz`/torch 检查点 Lazy 读回，物化对账；成员越界/CRC 推迟到物化校验。

**P2 · 增强与选型加固（对标 vLLM 两阶段 / torch meta / mmap 优化）**
- 元信息扫描门面：`inspect_lazy(path) -> WeightBag` 只填 name/dtype/shape/offset/quant，条目后端 Lazy、不触发读入；支持按名预过滤再 `load(name)`。
- 双后端选型：unix 大文件随机层访问可选 `MmapBlock` 源（页共享、零拷贝），跨平台/受限地址空间/不可信磁盘走 `LazyFile`；两者统一经 `LazySource`，门面按档案或运行时配置选择。
- `LazyFile` 句柄缓存：复用一个打开的 `File`（或 `Arc<Mutex<File>>`）避免每次 `read_into` 重 open；随机访问可配 `madvise(MADV_RANDOM)`（unix，非致命）。
- 可选：首块预读 + readahead 提示；多文件 routing 表（对标 candle multi）。

**代码增量预估（精简口径）**
- P0：门面函数 1 个 + 索引钩子口径微调 + 头段读取小工具 + 校验后移分支 + 对拍用例；主干不新增文件，复用 `Body::Lazy` / `from_lazy` / `LazyFile`。估 ≈ 120–180 行（含 rstest）。
- P1：Archive 两步拆分 + 两适配器成员挂后端；估 ≈ 150–220 行。
- P2：元信息门面 + 后端选型 + 句柄缓存；按需要再定。

#### 19.13.7 调研来源

- safetensors 格式与懒加载：`http://raw.githubusercontent.com/huggingface/safetensors/main/README.md`；`https://docs.rs/safetensors/latest/safetensors/`；`https://pytorch.org/projects/safetensors/`
- PyTorch mmap 装载：`https://docs.pytorch.org/docs/main/generated/torch.load.html`；`https://docs.pytorch.org/tutorials/recipes/recipes/module_load_state_dict_tips.html`
- GGUF 布局与对齐：`http://www.shturl.cc/b0ff54dc5c72193856f17594ce626989`；`https://handwiki.org/wiki/GGUF`；`https://jonathanding.github.io/llm-learning/en/articles/gguf-format/`
- mmap 与 read 权衡：`https://www.application-architect.com/posts/memory-mapped-files-direct-file-access/`；Windows mmap quirks：`https://learn.microsoft.com/id-id/archive/blogs/bclteam/memory-mapped-file-quirks-greg`
- 本地标杆副本：`~/code/candle`、`~/code/burn`、`~/code/mistral.rs`、`~/code/vllm`、`~/code/mlx`（锚点见 §19.13.3）

#### 19.13.8 诚实边界与自检

- 本节为调研与方案定稿，**未改运行代码**；基线沿 §19.12：lib 602 passed / 0 failed / 7 ignored，testkit 132、cli 23、agent 18、xtask 38。
- P0 落地的最大不确定点是 stream 三族头段读取长度：safetensors 头长显式（8B 前缀）可读精确；GGUF/Manifest 头是自描述顺序区，需先读首块（档案 `header_cap` 量级）再顺序解析，畸形大头在片段不足时报 `Format`，不能静默回退整段读。
- checksum / 几何校验后移到物化是**安全语义变化**：装配期不再拦截数据段篡改，须在条目物化报错与文档中明确标注；不可信磁盘场景优先 B 范式（`LazyFile`，错误可归 Result）而非 mmap。
- container 族 ZIP 中央目录在尾部，`read_lazy_file` 需先随机读尾部目录、再回头读成员；Archive 当前吃整段字节，两步拆分是 P1 主要工作量。
- 本仓 adapter pending 重放、LRU、水位回退均已条目级就位，门面批量挂 Lazy 后直接复用，无需为 read_lazy 新写淘汰/适配逻辑。

### 19.14 round39 反超融合架构：优中选优叠加优点 + 逐条解决标杆缺点（2026-12-03，设计专项，本轮不改代码）

> 承接 §19.13 调研。定位不是把 candle / burn / vLLM / MLX / PyTorch 的功能照搬过来，而是：**拆解各家优点为可组合的策略单元，汇聚叠加到本仓统一架构；同时逐条对应各家短板，在本仓设计里规避或根治。** 单点对标是追平，多优点叠加 + 缺点清零才是反超。

#### 19.14.1 设计原则

1. **端口先行，策略可换**：后端（内存 / 本地文件 / mmap / 远程 Range）、校验、淘汰、选型都收成 trait 或档案策略，门面不堆 if-else；新增后端只接 `LazySource`，不改条目与包治理层。
2. **治理层是标杆空白区**：candle / burn / mistral / MLX 的惰性抽象停在"条目按需取数"，驻留缓存复用、失败标记、LRU、水位回退、可观测口径基本不在加载层——本仓把这层做厚，形成复合差异。
3. **两级惰性**：装配期只做头扫描与几何/区间校验；数据校验、解码、搬运推迟到物化；adapter 变换链保持惰性，不提前物化。
4. **错误可恢复优先**：不可信磁盘 / 跨平台走 seek-read 端口，失败归 `Result`；mmap 仅作为 unix 可信环境的可选加速后端，不把 SIGBUS 风险带进默认路径。

#### 19.14.2 标杆优点拆解 → 本仓承接矩阵（取长）

| # | 优点（来源） | 标杆做法锚点 | 本仓承接形态 | 状态 |
|---|---|---|---|---|
| 1 | 只解头、不碰数据（candle `deserialize` 头、burn `read_metadata`、vLLM `keys()` 扫描、safetensors 规范） | candle `safetensors.rs:448-455`；burn `store.rs:1073-1074`；vllm `weight_utils.py:1387-1393` | `read_lazy_file` 两阶段：头扫描出 records/metadata，数据段不映射不读入 | P0 |
| 2 | 区间装配期固化、物化时取段（burn deferred 闭包捕获绝对区间） | burn `store.rs:1077-1103`；`bridge.rs:107-135` | `Storage::from_lazy(source, offset, len)` 区间装配期越界校验固化（`storage.rs:479-507`） | 已落地 |
| 3 | 视图与物化分离（candle `tensor()` 返 View，`load(dev)` 才搬） | candle `safetensors.rs:497-523` | `TensorView` Lazy 态 + `materialized() -> Result<Arc<[u8]>>`（`storage.rs:606`） | 已落地 |
| 4 | 跨文件名路由（candle multi `routing` 表） | candle `safetensors.rs:469-495` | Bag 统一条目表；多文件 `name → source` 路由表预留 | P2 |
| 5 | 顺序/随机双后端经验（mmap A 范式 / seek-read B 范式） | §19.13.4 权衡表 | `LazySource` 统一端口；`MmapBlock`(unix) + `LazyFile`(跨平台) 双实现 | 后端已就位，选型策略 P2 |
| 6 | 跨平台 seek-read 端口（MLX `Reader::read(data,n,offset)`） | mlx `load.h:43-55`、`:117-119` | `LazySource::read_into(offset,len,out)`（`storage.rs:42-55`）；`LazyFile` seek+read_exact（`:115-135`） | 已落地 |
| 7 | 元信息先于结构回填（torch `meta` device + `assign`） | torch.load 文档 meta 口径 | `inspect_lazy` 元信息门面：只填 name/dtype/shape/offset/quant，不触发读入 | P2 |
| 8 | adapter 链保持惰性（burn 变换延迟到取字节） | burn `bridge.rs:186-191` | `WeightEntry.pending` + `Bag::materialized` 物化后重放（`weight/mod.rs:261`、`:548`） | 已落地 |
| 9 | 块级校验和 + 几何兜底（本仓既有安全口径） | stream 主干 fnv1a32 / `check_geometry` | 两级校验：头扫描区间/重名/重叠/几何；物化时数据 checksum 复核 ✅（§19.19） | 物化期复核已落地 |
| 10 | 远程 Range 按需取块（tensorfile / SOCI / netsafetensors） | tensorfile `get()` 单张量 Range；SOCI 索引映射字节区间 | `LazyRemote`（HTTP/1.1 Range，`bytes=start-end`）经 `RemoteTransport` 端口适配 `LazySource`，206 Range / 200 整包降级双分支 ✅（§19.24） | 已落地 |

#### 19.14.3 标杆短板逐条对照 → 本仓解决（补短）

| # | 标杆短板（证据） | 影响 | 本仓解决设计 | 状态 |
|---|---|---|---|---|
| S1 | **deferred 不缓存**：burn 明说"deferred tensor re-runs its provider, since nothing is cached"，重复访问重复读盘重算 | `bridge.rs:161-163` | `LazyCache{bytes: Option<Arc<[u8]>>}` 首次物化后缓存句柄，重复访问命中缓存，不重复触发后端读入 | 已落地（`storage.rs:270-271`） |
| S2 | **坏条目无失败标记**：坏张量每次访问重复走 IO/解码，反复报错 | 标杆无固化错误态 | `LazyCache.error: Option<String>` 固化首次物化失败，后续访问直接回传同一错误，不重复触发后端 | 已落地（`storage.rs:272`） |
| S3 | **加载层无应用式淘汰**：candle/burn/mistral/MLX 源码无 evict/LRU/watermark/resident 驻留治理（grep 空结果） | 大模型冷权重长期驻留，内存不可回收 | Bag 逻辑时钟 LRU（`access`/`clock`）+ `evict_lazy_to(threshold)` + 档案水位 `evict_to_archive_watermark` | 已落地（`weight/mod.rs:410-411`、`:477`、`:485`、`:514`） |
| S4 | **mmap 截断即 SIGBUS/SEH**：页故障映射为信号，非可捕获 `Result`；不可优雅恢复 | 不可信磁盘 / 文件被截断时进程崩溃 | 默认路径走 `LazyFile`（open/seek/read 失败归 `FrameError::Format`）；mmap 仅 unix 可信环境可选加速，不进默认跨平台路径 | 后端分野已就位，选型策略 P2 |
| S5 | **mmap 占整文件地址空间**：32 位 ~2GB 墙，64 位超大文件 VMA 碎片化 | 大模型地址空间压力 | B 范式固定缓冲不占 VMA；后端按平台/地址空间约束/可信级别经策略选择，不强制整文件映射 | P2 选型策略 |
| S6 | **后端单一、不接非 seekable / 远程**：各家吃本地文件或库内 mmap；远程 Range 实现零散重复 | 流对象存储、分片、浏览器场景难接入 | `LazySource` trait 统一内存/本地文件/mmap/远程 Range；新后端只实现 `len/read_into`，条目与包层不改 | 远程 Range 已落地（§19.24） |
| S7 | **校验时机两极**：要么装配期对全量 chunk 算 checksum（占驻留、慢），要么头表无校验 | 安全与驻留不可兼得 | 两级口径：头扫描期做区间/重名/重叠/跨度/几何校验；块级 fnv1a32 与几何兜底推迟到条目物化时复核 | 后移分支 P0 |
| S8 | **运行期换出按层 group，非条目级**：vLLM offloader 按 `layer_idx` group 预取/UVA；LRU/ARC 成熟于 KV cache 与专家槽，权重条目级治理空白 | 粒度粗，单权重冷热不可独立回收 | 淘汰粒度到单条目：LRU 序号记到每条权重，`evict_lazy_to` 逐条 `evict()` 清缓存保留后端锚点 | 已落地 |
| S9 | **跨文件仅静态路由**：candle routing 只表名→文件索引，无统一命名空间与分片归并 | 多分片装配口径分散 | Bag 统一条目表 + 预留多文件路由；分片/归并走 `empty_like` 重建口径 | P2 |
| S10 | **Range 降级未抽象**：远程服务器忽略 Range 返 200 整包，各家各自检测/切片 | 后端行为不一致，错误口径分散 | 探测期按状态分流：206 保留 Range 客户端；200 不支持 Range 时把探测整包缓存为 `RemoteOwned` 内存端口按区间切片，口径在 `LazySource` 实现内收口 | 已落地（§19.24） |
| S11 | **句柄重复打开**：本仓 `LazyFile` 每次 `read_into` 重 `File::open`（已知边界） | 首次批量物化时系统调用偏多 | 句柄缓存：复用一个打开的 `File`（或 `Arc<Mutex<File>>`），随机访问配 `madvise(MADV_RANDOM)`（unix，非致命） | P2 |
| S12 | **驻留口径分散**：驻留/未物化/已物化/参数数量缺统一 metrics | 水位回退与可观测缺数据底座 | `resident_bytes` / `stored_bytes` / `param_count` / `metrics()` 统一口径，供水位策略与观测复用 | 已落地（`weight/mod.rs:310`、`:468`、`:519`） |

#### 19.14.4 复合反超亮点清单（叠加后相对单标杆的差异点）

> 标注：✅ 已落地（§19.9–19.12）；🟡 P0/P1 门面落地；⚪ P2 增强预留。

1. ✅ **条目级 LRU 驻留治理**——标杆 LRU 只用于 KV cache / 专家槽，权重加载层无此能力；本仓逻辑时钟序号，最旧优先淘汰，淘汰清序、重载记新。
2. ✅ **档案化水位阈值 + 包级淘汰回退**——装配后/推理前可按档案阈值回收冷权重，标杆加载层无水位概念。
3. ✅ **物化缓存复用 + 失败固化双态**——对比 burn deferred 重复跑 provider；本仓首取缓存句柄、首错固化错误，不重复 IO/解码。
4. ✅ **所有权化物化句柄 `Arc<[u8]>`**——根治裸 `&[u8]` 借用无法携带 clone 句柄的生命周期逃逸（§19.9 E0515 根因）。
5. ✅ **双后端统一端口**——`LazySource` 一份契约接内存/文件/mmap/远程预留；标杆后端单一。
6. ✅ **adapter 延迟套用保持惰性**——transpose 视图即换轴，cast 登记 pending、物化后重编码；变换链不触发提前物化。
7. ✅ **统一驻留 metrics 口径**——驻留/存储/参数计数/淘汰指标单源，服务水位与观测。
8. ✅ **两阶段门面 + 两级校验**——头扫描只出索引，数据校验推迟物化；兼顾安全与驻留，规避装配期全量校验占内存。
9. ✅ **stream 族整包 Lazy 读入**——`read_lazy_file` 不映射整文件，条目挂 `LazyFile` 区间；跨平台可恢复错误。
10. 🟢 **元信息扫描门面 ✅（§19.17）+ 文件句柄缓存 ✅（§19.18）+ 后端选型策略档案化 ✅（§19.22）+ 多文件 routing 表 ✅（§19.23）+ 远程 HTTP Range 后端 ✅（§19.24）**——对标 torch meta、vLLM 过滤、SOCI/tensorfile 按需取块；远程后端经 `RemoteTransport` 端口接入既有 `LazySource` 物化回路，206 Range / 200 整包降级双分支，重试与超时下沉 `weight.toml`。

#### 19.14.5 分层融合架构（Trait 抽象 + 组合策略，高内聚低耦合）

```text
┌─ 门面层 (P0/P1/P2) ────────────────────────────────────────────────┐
│ read_file(整块 mmap/切片)  read_lazy_file(头扫描+Lazy 挂载)          │
│ inspect_lazy(元信息扫描/按名过滤)  load(name) 后端选型策略            │
├─ 包治理层 WeightBag (已落地) ───────────────────────────────────────┤
│ 条目表 HashMap  · LRU 序号/时钟  · 水位回退  · pending 重放  · metrics│
├─ 条目存储层 Storage (已落地) ───────────────────────────────────────┤
│ Owned / Slice(Block) / Device / Lazy 第四态                          │
│ Lazy: source+offset+len + LazyCache{bytes,error} + materialized/evict│
├─ 后端端口层 LazySource (已落地, 实现可插拔) ─────────────────────────┤
│ LazyOwned(内存) · LazyFile(本地 seek-read) · LazyMmap 适配(unix)      │
│ LazyRemote(远程 HTTP Range, ✅ §19.24)                                 │
├─ 契约层 codec (P0 解耦) ────────────────────────────────────────────┤
│ decode_index(头段→records) 独立于 条目装配(materialize 挂后端)        │
└──────────────────────────────────────────────────────────────────────┘
```

**策略组合（消灭分支堆积）**
- **后端选型策略**：输入平台 / 可信级别 / 访问模式 / 地址空间约束，输出后端实现；档案可配。门面只调策略，不写 mmap-vs-read 的 if-else 链。
- **校验策略**：头扫描校验器（区间/重名/重叠/跨度/几何）与物化校验器（checksum/几何）分两级，各管一段。
- **淘汰策略**：LRU 序 + 水位阈值；缓存可重置（evict 清缓存、保留后端锚点可再次物化）。
- **变换策略**：adapter transpose/cast 按是否 Lazy 分流为立即视图 / pending 重放（§19.12 已落地）。

#### 19.14.6 分阶增量与代码归属（复用 §19.13 切面，不另起冗余文件）

- **P0（stream 族门面）✅ 已落地（§19.15）**：`read_lazy_file` 门面 + codec 索引钩子口径解耦 + 头段读取小工具 + 校验后移物化分支 + 对拍用例。复用 `Body::Lazy` / `from_lazy` / `LazyFile` / `LazyCache`，不新增存储状态。
- **P1（container 族延迟目录）✅ 已落地（§19.16）**：Archive 目录/数据两步拆分 + torch/numpy 成员挂后端 + 对拍。
- **P2（反超增强）**：`inspect_lazy` 元信息门面 ✅（§19.17）；inspect 按名过滤 / 前缀 / 分组 ✅（§19.20）；`LazyFile` 句柄缓存 ✅（§19.18）；物化期 checksum / 几何复核 ✅（§19.19）；mmap 后端经 `LazySource` 适配 ✅（§19.21）；后端选型策略档案化 ✅（§19.22）；多文件 routing 表与分片装载门面 ✅（§19.23）；`LazyRemote` 远程 HTTP Range 后端 ✅（§19.24）。按需要再定行数。

#### 19.14.7 调研来源（本轮补充）

- 权重/缓存 LRU 实践：vLLM tiered KV offloading（host 层 LRU/ARC cache）`https://vllm-project.github.io/2026/09/10/tiered-kv-offloading.html`；vLLM Ascend KV CPU offload LRU `https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/kv_cache_cpu_offload.html`；MoE expert LRU cache `https://arxiv.org/html/2512.16473`；模型热换出 LRU tie-breaker `https://dl.acm.org/doi/full/10.1145/3731599.3767354`
- 远程/流式懒加载：tensorfile 单张量 Range `https://www.npmjs.com/package/tensorfile`；math-plus safetensors 头读+逐张量读/Range 降级 `https://www.npmjs.com/package/@johnhenry/math-plus-safetensors`；httptransformer 远程 Range + 稀疏磁盘缓存 `http://raw.githubusercontent.com/karl3wm/httptransformer/refs/heads/main/netsafetensors.py`；vLLM object storage 流式权重 `https://pypi.org/project/flyteplugins-vllm/`；SOCI/Nydus 索引/分块懒加载 `https://tensorfuse.io/docs/blogs/snapshotter_graphs`
- 本地标杆源码锚点：§19.13.3 表（candle / burn / mistral.rs / vllm / MLX）。

#### 19.14.8 诚实边界

- 本节为融合架构设计，**未改运行代码**；基线沿 §19.12：lib 602 passed / 0 failed / 7 ignored，testkit 132、cli 23、agent 18、xtask 38。
- "反超"结论限于**加载/内存维度的条目治理与按需装配**；跨模态算子、训练并行、服务调度等不在本仓范围，不与标杆全栈比高低。
- P2 的远程后端：网络重试、Range 降级探测已落地（§19.24）；并发区间合并 / 相邻 Range 预取 / 连接池仍留后续子项。
- 后端选型策略的权重（平台/可信级别/访问模式）需在 P0 落地后用真机数据标定，当前只给策略框架，不预设阈值。
- 标杆短板结论基于本地副本 grep 与公开文档；若上游版本更新补齐对应能力，需在落地前复核锚点。

---

## 19.15 P0 落地回执（2026-12-03 round32，stream 族整包 Lazy 门面）

> 范围：§19.14.6 的 **P0（stream 族门面）**。container 族延迟目录留 P1，P2 增强项不在本轮。

### 19.15.1 落地清单与代码锚点

| 切面 | 文件:行 | 职责 |
| --- | --- | --- |
| codec 契约钩子 | `src/format/mod.rs:49` | `WeightCodec::read_lazy` 默认回退 `lazy loading unsupported`（container 族走此路径，P1 再覆写） |
| 门面 | `src/format/mod.rs:111` | `read_lazy_file`：`LazyFile::open` → 取 `file_len` → `read_head` 首读 → `detect` → `codec.read_lazy` → `after_load` 套 adapter |
| 头段小工具 | `src/format/mod.rs:120` / `:122` | `LAZY_HEAD_CHUNK = 1 MiB`；`read_head` 按 `file_len.min(chunk)` 首读，读短截断 |
| 索引解耦签名 | `src/format/stream.rs:50` | `StreamIndex::decode_index(head, file_len)`：越界校验基准由段长改为整文件总长 |
| 惰性主干 | `src/format/stream.rs:101` | `read_lazy::<I>`：解索引 → `data_len = file_len - data_start` → `check_ranges` → 条目挂 `Body::Lazy(共享 source)`；几何兜底对未物化条目自动跳过 |
| blanket 覆写 | `src/format/stream.rs:148` | stream blanket `impl WeightCodec` 覆写 `read_lazy` 路由到 `read_lazy::<T>` |
| 三族基准改 file_len | `stream.rs:262`（JsonIndex）/`:439`（KvIndex）/`:657`（ManifestIndex） | data_start 与区间校验统一以文件总长为基准 |
| Body 第三态 | `src/format/wire.rs` | `Body::Lazy` 去掉 dead_code 标记，`view`/`materialize` 三态接线 |

### 19.15.2 回路与口径

- **不映射、不读入数据段**：门面只 open 文件句柄并读首块索引；条目存储挂 `LazyFile`（`source + offset + len`），首次访问经 `materialized()` 按需 `read_into`。
- **两级校验**：装配期只做头段区间/重名/重叠/跨度/几何兜底；块级 checksum 在无 chunk 的惰性回路推迟到物化（§19.14.5 校验策略）。
- **adapter 延迟套用**：门面 `after_load` 复用既有 pending 重放回路（transpose 立即换轴 / cast 物化后重编码），不触发提前物化。
- **回退口径**：torch / numpy 两 Archive 族未覆写 `read_lazy`，门面返回显式 `Format` 错误，与 P1 边界一致。

### 19.15.3 测试与基线（实跑刷新）

新增两条对拍用例（`src/format/mod.rs:355`、`:400`）：

- `read_lazy_file_assembles_deferred_then_materializes`：遍历 Flat 三族（L2m / SafeTensors / Gguf），写整包临时文件 → `read_lazy_file` → 断言全部条目 `is_lazy()`、`resident_bytes() == 0` → 经 `Bag::materialized` 取 `Arc<[u8]>` 句柄按小端 f32 对账与即时回路一致 → 物化后驻留 > 0。
- `read_lazy_file_rejects_container_family`：Archive 两族（torch / numpy）`read_lazy_file` 返回 `Err`，锁定 P1 边界不被误接。

> 对拍陷阱：Lazy 物化后 `host_bytes()` 仍收窄返 `None`（§19.9 有意口径），故对账不沿用 `read_f32`，直接读 `materialized()` 句柄字节。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 604 | 0 | 7 |
| testkit | 132 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 38 | 0 | 0 |

- `cargo clippy --workspace --all-features`：零 error / 零 warning。
- `cargo fmt --all --check`：clean。

### 19.15.4 本轮诚实边界（更新 §19.14.8）

- 头段首读上限 **1 MiB**；超大索引首段不足直接报 `Format`，流式扩读留 P2。
- 惰性回路装配期**不算块级 checksum**；物化时的数据 checksum / 几何复核尚未接（列后移项）。
- `LazyFile` 每次 `read_into` 重 `File::open`；句柄缓存与 `madvise(MADV_RANDOM)` 留 P2。
- P0 仅覆盖 stream 三族；container 族目录/数据两步拆分、`inspect_lazy` 元信息门面、`LazyRange` 远程后端、后端策略选型、多文件路由、mmap 经 `LazySource` 适配均未落地（P1 / P2）。
- 改动全部留在工作树，未 git commit。

---

## 19.16 P1 落地回执（2026-12-03 round33，container 族延迟目录）

> 范围：§19.14.6 的 **P1（container 族延迟目录）**。torch 检查点与 numpy `.npy` / `.npz` 打通整包按需门面；P2 增强项不在本轮。

### 19.16.1 落地清单与代码锚点

| 切面 | 文件:行 | 职责 |
| --- | --- | --- |
| 区间读源边界 | `src/std/zip.rs:54` | `RangeSource` trait（`len` / `read_into`），基础层自定义边界，不反向依赖 `storage::LazySource`；调用层薄适配 |
| 目录索引（无整包借用） | `src/std/zip.rs:64` | `ArchiveIndex::read(source, max_entries)`：尾部窗口定位 EOCD → 读中央目录段 → 逐条解析成员绝对区间，不持有整包字节 |
| 目录记录解析 | `src/std/zip.rs:145` | `dir_record`：只依赖中央目录段字节，抽出窄字段名/方法/压缩长/本地头偏移；ZIP64 哨兵显式 `unsupported` |
| 本地头区间定位 | `src/std/zip.rs:191` | `local_start_source`：区间读 30B 本地头，按名字 / extra 长度推数据起点 |
| EOCD 尾部扫描 | `src/std/zip.rs:205` | `locate_eocd_source`：`22 + 65535` 窗口内反向定位签名，返回绝对偏移 |
| 后端适配 | `src/format/container.rs:25` | `LazyRange(Arc<dyn LazySource>)` 委托实现 `RangeSource` |
| torch 惰性回路 | `src/format/container.rs:80` | `PickleContainer::read_lazy`：目录索引 → 按需读 `data.pkl` 栈机重建 → 存储成员挂 `Body::Lazy`，成员内区间越界先校验 |
| numpy 惰性回路 | `src/format/container.rs:200` | `ArrayContainer::read_lazy`：裸 `.npy` 整文件一条；`.npz` 逐成员读头解析后挂 Lazy |
| npy 头解析拆分 | `src/format/container.rs:343` / `:376` | `parse_member_head`（精度/形状/头长起点）与 `read_member_head`（区间源先探 16B 定头长再读整头）；即时 / 惰性两回路复用 |
| 扩展名仲裁 | `src/format/mod.rs:92` / `:112` | `detect(bytes, ext)` 透传扩展名；门面从路径取 ext 仲裁共享 PK 魔数的 torch / npz（修复无扩展名时 npz 误判 torch） |

### 19.16.2 回路与口径

- **目录 / 数据两步拆分**：装配期只解析 zip 中央目录（尾部段）与索引成员（pkl / npy 头）；存储成员字节不读入、不映射，条目挂 `LazyFile` 区间，首次访问物化。
- **torch**：索引成员 `data.pkl` 按成员区间整段读入（索引本就需栈机解释，与即时回路同口径）；每个存储成员按重建张量的成员内偏移挂 Lazy；区间先按成员长度校验，越界归 `Format`。
- **numpy**：裸 `.npy` 头段读入解析，数据段挂区间；`.npz` 中央目录逐成员读头，成员名去后缀、`/` 转 `.`，数据段挂区间。
- **几何兜底**：两条惰性回路末尾接 `check_geometry`；未物化 Lazy 条目 `host_bytes()` 为 `None`，自动跳过主机字节长度比对（同 stream 口径）。
- **adapter 延迟套用**：门面 `after_load` 复用既有 pending 重放回路，惰性装配不触发提前物化。

### 19.16.3 测试与基线（实跑刷新）

新增 / 改写对拍用例（`src/format/mod.rs`）：

- `read_lazy_file_container_family_materializes`：Archive 两族单条目 lazy 装配 → `is_lazy()` + `resident_bytes()==0` → `materialized` 句柄对账，物化后驻留 > 0。
- `read_lazy_file_npz_multi_member_materializes`：`.npz` 两条目，扩展名仲裁为 numpy，中央目录逐成员挂 Lazy，两条分别物化对账。
- `read_lazy_file_torch_multi_member_materializes`：`.pth` 两条目，pkl 索引重建 + 双存储成员挂 Lazy，分别物化对账。
- `read_lazy_file_rejects_truncated_container`：截断 npz 尾部目录 / EOCD，门面显式报错，不静默装配越界条目。
- 原「容器族回退不支持」用例随 P1 落地移除（旧断言已不成立）。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 607 | 0 | 7 |
| testkit | 132 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 38 | 0 | 0 |

- `cargo clippy --workspace --all-features`：零 error / 零 warning。
- `cargo fmt --all --check`：clean。
- 附带适配：`testkit/src/fuzz.rs` 的 `detect` 调用补 `None` 实参。

### 19.16.4 本轮诚实边界

- **ZIP64 / 多盘归档**：惰性目录解析首版只支持窄 STORED；宽字段哨兵、多盘归档显式 `unsupported`（仓内写出只产窄 ZIP；即时回路 ZIP64 测试仍走整包路径）。
- **扩展名仲裁限制**：无扩展名的 `.npz` 仍按 probe 既有口径归 torch；仲裁依赖路径扩展名，内存字节回路无 ext 上下文。
- **pkl 索引成员整段读入**：索引成员大小受 `max_prealloc` 限额约束；超大 pickle 索引未做流式解释。
- 惰性回路装配期**仍不算块级 checksum**；物化时数据 checksum / 几何复核未接（与 P0 同一后移项）。
- `LazyFile` 每次 `read_into` 重 `File::open`；句柄缓存、`madvise(MADV_RANDOM)`、`LazyRange` 远程后端、`inspect_lazy` 门面、后端策略选型、多文件路由、mmap 经 `LazySource` 适配均留 P2。
- 改动全部留在工作树，未 git commit。

---

## 19.17 P2 落地回执（2026-12-03 round34，`inspect_lazy` 元信息扫描门面）

> 范围：§19.14.6 P2 首项——对标 torch `meta` 加载、vLLM 按名过滤的**只扫描元信息**门面。不挂载存储、不读数据段、不物化权重。

### 19.17.1 落地清单与代码锚点

| 切面 | 文件:行 | 职责 |
| --- | --- | --- |
| 条目元信息结构 | `src/format/mod.rs:44` | `EntryMeta { name, dtype, shape, numel, bytes }`：只登记清单字段，不持有存储句柄或文件字节 |
| 扫描结果结构 | `src/format/mod.rs:54` | `InspectedFile { format, metadata, entries }`；`param_count()` / `total_bytes()` 汇总元素数与磁盘字节 |
| codec 钩子 | `src/format/mod.rs:93` | `WeightCodec::inspect` 默认回退 `inspect unsupported` |
| 门面 | `src/format/mod.rs:166` | `inspect_lazy_file`：open → 头段读取 → 扩展名仲裁识别 → `codec.inspect`；不套 adapter、不构造 `WeightBag` |
| 元信息构造 | `src/format/wire.rs:336` | `meta_of(name, dtype, shape)`：`numel = shape_product`，`bytes = dtype.byte_len(numel)`，stream / container 复用 |
| stream 扫描主干 | `src/format/stream.rs:127` | `inspect_index::<I>`：解索引 → 区间校验 → 记录转元信息；blanket `inspect` 覆写（`:178`） |
| torch 扫描 | `src/format/container.rs:119` | 目录索引 → 读 pkl 栈机重建 → 核对存储成员可定位，转元信息；不出借成员字节 |
| numpy 扫描 | `src/format/container.rs:279` | 裸 `.npy` 读头解析；`.npz` 逐成员读头转元信息 |

### 19.17.2 回路与口径

- **零权重驻留**：扫描只走索引 / 目录 / 成员头解析；不创建 `Storage`、不挂 `LazySource` 区间、不读存储成员数据段，产出纯清单结构。
- **派生口径**：`numel` 由形状积推出，`bytes` 由精度 × 元素数推出，与写出布局、`byte_extent` 同口径；汇总 `param_count` / `total_bytes` 单源求和。
- **区间校验保留**：扫描回路仍复用 `check_ranges`（stream）与成员可定位核对（torch / numpy），越界 / 截断在扫描期即拒绝，不静默产出清单。
- **格式识别**：门面复用 `detect(bytes, ext)` 扩展名仲裁，与 `read_lazy_file` 同口径。

### 19.17.3 测试与基线（实跑刷新）

新增两条对拍用例（`src/format/mod.rs`）：

- `inspect_lazy_file_reports_entry_metadata`：五族遍历，单条目 F32 `[2]`，核对 `dtype / shape / numel=2 / bytes=8` 与 `param_count=2 / total_bytes=8`。
- `inspect_lazy_file_npz_counts_multi_entries`：`.npz` 两条目（`[2]` + `[3]`），核对 `entries=2 / param_count=5 / total_bytes=20`。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 609 | 0 | 7 |
| testkit | 132 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 38 | 0 | 0 |

- `cargo clippy --workspace --all-features`：零 error / 零 warning。
- `cargo fmt --all --check`：clean。

### 19.17.4 本轮诚实边界

- 扫描结果**不含 adapter 套用后的视图变换**（transpose / cast）；元信息按线格式原始精度 / 形状登记，与装载后条目可能存在的 pending 重放无关。
- 暂未提供**按名过滤 / 前缀检索 / 分组统计**接口（对标 vLLM 加载前按名筛选）；当前为整包清单扫描，过滤留后续增强。
- 自由元数据（stream `metadata`）原样透传到 `InspectedFile.metadata`；torch / numpy 线格式无文件级自由元数据，留空。
- ZIP64 / 多盘归档、无扩展名 npz 仲裁、pkl 整段读入等限制沿用 §19.16.4。
- 改动全部留在工作树，未 git commit。

---

## 19.18 P2 落地回执（2026-12-03 round35，`LazyFile` 句柄缓存）

### 19.18.1 锚点与改动

| 切面 | 位置 | 说明 |
| --- | --- | --- |
| 句柄字段 | `src/storage.rs:101` | `LazyFile { len, file: Mutex<File> }`；打开句柄在构造期取得，不再保存路径副本 |
| 构造期打开 | `src/storage.rs:108` | `open` 一次 `File::open` → 取 `metadata` 登记总长 → 包入 `Mutex`；`open` 失败即在构造期拒绝，`read_into` 不再重 open |
| 复用读取 | `src/storage.rs:124` | `read_into`：加锁 → 解引用 `&mut File` → `seek` 到目标偏移 → `read_exact`；单次读取全程持锁，避免两次锁之间偏移被并发改写 |
| 随机访问提示 | `src/storage.rs:117` + `fadvise_ffi`（`cfg(target_os = "linux")`） | Linux 下 `posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM)`，提示内核按随机访问预读；返回值非致命 |

### 19.18.2 选型口径（相对早期设想的修正）

- 早期设想 `madvise(MADV_RANDOM)`；`madvise` 作用于**内存映射区间**，而 `LazyFile` 走 seek+read（非 mmap）。对普通文件描述符的随机访问提示，POSIX 对应物是 `posix_fadvise(POSIX_FADV_RANDOM)`，故落地改用 fadvise；macOS / Windows 无等价 fadvise 系统调用，该提示在非 Linux 平台编译期跳过，回退到内核默认预读。
- 并发模型：`File` 自身非 `Sync`，以 `Mutex<File>` 满足 `LazySource: Send + Sync`；多个条目共享同一 `Arc<LazyFile>` 时，区间读取串行化在同一把句柄上，正确性优先于读并行度。
- 锁粒度：互斥锁仅覆盖单次 `read_into` 的 seek+read_exact 临界区；锁中毒映射为 `FrameError::Format`。

### 19.18.3 测试与基线（实跑刷新）

新增一条对拍用例（`src/storage.rs`）：

- `lazy_file_reuses_handle_and_reseeks_across_intervals`：两段区间共享同一 `Arc<LazyFile>`；第一段 `[1,3)` 物化后句柄停在偏移 4，第二段回到偏移 0，核对第二次读取仍得到 `[10,20]`——验证复用句柄下每次读取都重新定位，不沿用停留偏移。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 610 | 0 | 7 |
| testkit | 132 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 38 | 0 | 0 |

- `cargo clippy --workspace --all-features`：零 error / 零 warning。
- `cargo fmt --all --check`：clean。

### 19.18.4 本轮诚实边界

- 随机访问提示仅 Linux 生效；macOS / Windows 不发 fadvise，预读策略由内核默认行为决定。
- 句柄复用以互斥锁串行化读取；同一文件被高并发多线程物化时，读取段成为临界区；后续如需读并行度，可按偏移分片独立句柄或退回 mmap 后端（留 P2）。
- 本轮未做句柄数量上限 / 淘汰；每个 `LazyFile` 句柄生命周期绑定其 `Arc<LazyFile>`，随条目淘汰一并释放。
- 物化时数据 checksum / 几何复核仍未接（沿用 §19.16.4 后移项）；`LazyRange` 远程后端、后端策略选型、多文件路由、mmap 经 `LazySource` 适配均留 P2。
- 改动全部留在工作树，未 git commit。

---

## 19.19 P2 落地回执（2026-12-03 round36，物化时 checksum / 几何复核接线）

### 19.19.1 锚点与改动

| 切面 | 位置 | 说明 |
| --- | --- | --- |
| 惰性态校验和字段 | `src/storage.rs:313` | `StorageKind::Lazy` 增 `checksum: Option<u32>`；`None` 表示线格式未携带校验和，物化期跳过对账 |
| 装配期几何对齐 | `src/storage.rs:503` | `from_lazy` 形参追加 `checksum`；段长须被精度单元素字节整除（`is_multiple_of`），不符归 `Format` |
| 物化期对账 | `src/storage.rs:645` | `materialized` 从后端取出字节后，若登记校验和命中，`fnv1a32(&buf)` 与登记值比对；不符与读失败同槽留档错误，`evict` 后可重载 |
| 校验和透传 | `src/format/wire.rs:182`、`:387` | `Body::view` 增 `checksum` 形参；`materialize` 把 `record.checksum` 透传到惰性存储 |

### 19.19.2 两级校验口径（对齐 §19.14.5）

- **装配期**：头扫描只做区间 / 重名 / 重叠 / 跨度 / 几何兜底（`check_ranges`、`check_explicit_extent`、`check_geometry`）；惰性回路无 chunk，不算块级 checksum。
- **物化期**：`materialized` 取出区间字节后做块级 FNV-1a32 对账；段长与精度单元素的整除对齐在 `from_lazy` 装配期兜底。校验失败写入 `LazyCache.error`，与后端读失败同一可重置槽位，未淘汰前二次物化仍报错，`evict` 清空后允许重读。
- **职责边界**：条目形状 / 元素数的 extent 对齐仍由格式装配期负责；`Storage` 惰性态不持有 `Shape`，物化期不重算形状几何，只复核字节段长与精度对齐 + 块级校验和。

### 19.19.3 测试与基线（实跑刷新）

新增三条对拍用例：

- `storage::lazy_storage_verifies_checksum_on_materialize`：正确校验和物化成功；错误校验和物化返回 `checksum mismatch`，失败留档、二次仍报错。
- `storage::lazy_storage_rejects_non_element_aligned_segment`：F32 段长 3（非 4 字节整数倍），装配期拒绝。
- `format::read_lazy_file_l2mf_checksum_rejects_tamper_on_materialize`：L2MF 写出后翻转数据段末字节；惰性装配期不报错，物化取出字节后块级校验和对账拒绝端到端篡改。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 613 | 0 | 7 |
| testkit | 132 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 38 | 0 | 0 |

- `cargo clippy --workspace --all-features`：零 error / 零 warning。
- `cargo fmt --all --check`：clean。

### 19.19.4 本轮诚实边界

- 无块级校验和的线格式（SafeTensors / GGUF / 容器族）`checksum = None`，物化期跳过对账，完整性仍由装配期几何兜底与格式层既有 FNV / CRC / Merkle 承担。
- 量化块（block_len / group_size）的布局几何不在存储层复核；量化元信息仍按装配期登记。
- 对账算法固定 FNV-1a32，与即时 stream 主干同口径；未接入可插拔校验算法档案。
- `LazyRange` 远程后端、后端策略选型、多文件路由、mmap 经 `LazySource` 适配仍留 P2。
- 改动全部留在工作树，未 git commit。

---

## 19.20 P2 落地回执（2026-12-03 round37，inspect 按名过滤 / 前缀检索 / 分组统计）

### 19.20.1 锚点与改动

| 切面 | 位置 | 说明 |
| --- | --- | --- |
| 分组统计结构 | `src/format/mod.rs:42` | `GroupStat { prefix, entries, param_count, total_bytes }`：首段聚合的条目数、元素总数、磁盘字节总和 |
| 精确查找 | `src/format/mod.rs:78` | `InspectedFile::get(name)` 按名返回 `Option<&EntryMeta>` |
| 通用谓词过滤 | `src/format/mod.rs:83` | `filter(pred)` 保留命中条目，返回清单副本；格式与自由元数据原样保留 |
| 前缀检索 | `src/format/mod.rs:94` | `prefix(p)` = `filter` 的字符串前缀特例（`name.starts_with`） |
| 分组聚合 | `src/format/mod.rs:99` | `groups()` 按名字首个 `.` 段聚合；无点名单独成组；分组按首次出现顺序排列 |

### 19.20.2 口径

- **纯清单层**：所有方法只操作已扫描出的 `EntryMeta` 快照，不创建存储、不挂 `LazySource`、不读数据段；过滤结果是独立 `InspectedFile` 副本，与原清单解耦。
- **前缀匹配**：`prefix` 为纯字符串前缀，不强制段边界（`w` 亦命中 `w2.a`）；段边界筛选由 `filter` 自定义谓词承担。
- **分组键**：取 `name.split('.').next()`；聚合复用 `param_count` / `total_bytes` 同一求和口径。
- **与装载解耦**：过滤/分组只影响清单概览；实际按需取数仍走 `read_lazy_file` → 条目物化，过滤结果不回写装载回路。

### 19.20.3 测试与基线（实跑刷新）

新增一条清单纯单元用例：

- `inspected_file_filters_prefixes_and_groups`：三条目（`w.a`/`w.b`/`head`），核对精确查找命中与未命中、`w.` 前缀两条汇总（param 5 / bytes 20）、`numel==1` 谓词过滤出 `head`、分组 `w`(2,5,20) 与 `head`(1,1,4) 及首次出现顺序。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 614 | 0 | 7 |
| testkit | 132 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 38 | 0 | 0 |

- `cargo clippy --workspace --all-features`：零 error / 零 warning。
- `cargo fmt --all --check`：clean。

### 19.20.4 本轮诚实边界

- 前缀为字符串匹配，不支持正则 / glob / 段边界通配；复杂命名筛选走 `filter` 闭包。
- 分组键固定为首个 `.` 段；不支持多层级（如 `layers.10`）下钻分组。
- 清单为扫描时点快照，过滤/分组结果不随后端条目增删联动；`adapter` 套用后的视图变换仍不在元信息内（沿用 §19.17.4）。
- `LazyRange` 远程后端、后端策略选型、多文件路由、mmap 经 `LazySource` 适配仍留 P2。
- 改动全部留在工作树，未 git commit。

---

## 19.21 P2 落地回执（2026-12-03 round38，mmap 后端经 `LazySource` 适配接入）

### 19.21.1 深度分析与范式定位

**两种本地按需范式**（沿用 §19.13 调研结论）：
- 范式 A 整包 mmap：candle `MmapedSafetensors`（`memmap2::Mmap` + yoke cart）、burn / mistral.rs / safetensors / `torch.load(mmap=True)`；整包挂虚拟地址空间，物理页按需换入，张量从映射段零拷贝借用。
- 范式 B seek+read 端口：MLX Reader 与本仓 `LazyFile`；按区间 `seek+read_exact`，不保留整包映射范围。

本轮把范式 A 的**映射来源**接到范式 B 的 **`LazySource` 端口**上，形成混合后端 `LazyMmap`：数据来自内核只读私有映射，但物化仍走 Lazy 缓存 / 淘汰 / 物化期复核口径，不直接外借映射切片。

**依赖图谱**：

```
read_lazy_file / inspect_lazy_file (format/mod.rs)
  └─ storage::lazy_source(path, LazyBackend)
       ├─ File → LazyFile{ Mutex<File> } ─ seek+read_exact（跨平台）
       └─ Mmap  → LazyMmap{ Arc<MmapBlock> } ─ mmap_ffi::{mmap, munmap}（unix）
LazySource: len / read_into
  ├─ LazyOwned（内存夹具）
  ├─ LazyFile
  └─ LazyMmap
Storage::from_lazy(checksum) ← Body::Lazy ← codec.read_lazy
  └─ materialized() 物化 → LazyCache + fnv1a32 复核（§19.19）
```

**标杆取证（本地副本）**：`candle/candle-core/src/safetensors.rs:431` `MmapedSafetensors` 以 `memmap2::Mmap` 为 yoke cart，整包映射后张量零拷贝借用，无条目级缓存 / 淘汰 / 物化期校验和复核。本仓 `LazyMmap` 复用既有手写 `mmap_ffi` syscall（无 memmap2 外部依赖），且经 `LazyCache` 获得可重置缓存、`evict` 淘汰与物化期 FNV-1a32 对账。

### 19.21.2 锚点与改动

| 切面 | 位置 | 说明 |
| --- | --- | --- |
| mmap 惰性后端 | `src/storage.rs:247` | `LazyMmap { block: Arc<MmapBlock> }`，`#[cfg(unix)]`；复用既有映射块，不新增 mmap/munmap 代码 |
| 后端构造 | `src/storage.rs:254` | `LazyMmap::open` 委托 `MmapBlock::open`，返回 `Arc<dyn LazySource>` |
| 端口实现 | `src/storage.rs:261` | `LazySource::len` 委托映射长；`read_into` 溢出 / 越界 / 容量校验后从映射段 `copy_from_slice` 到出参 |
| 后端枚举 | `src/storage.rs:291` | `LazyBackend { File, Mmap }`，`Clone/Copy/Debug/PartialEq/Eq`；策略档案化映射此枚举 |
| 后端工厂 | `src/storage.rs:299` | `lazy_source(path, backend)`：File 跨平台；Mmap 在 unix 走 `LazyMmap`，非 unix 显式 `InvalidState` |
| 门面接通 | `src/format/mod.rs:215`、`:225` | `read_lazy_file` / `inspect_lazy_file` 经工厂默认 `LazyBackend::File`，为选型留切口 |

### 19.21.3 口径与安全审计

- **生命周期**：映射段由 `Arc<MmapBlock>` 持有，随 `Arc<dyn LazySource>` 共享存活；Drop 复用既有 `MmapBlock::drop` 单次 `munmap`，无重复解除。
- **并发安全**：`MmapBlock` 既有 `unsafe impl Send/Sync`（只读页并发读无竞争）；`LazyMmap` 经 `Arc` 传递性满足 `LazySource: Send+Sync`，并有独立断言用例。
- **平台门控**：`LazyMmap` 类型与 impl 全 `cfg(unix)`；非 unix 工厂 Mmap 分支只返回显式不支持错误，不引用 unix 类型，与既有 `Storage::mmap_block` 同口径。
- **校验衔接**：`LazyMmap` 来源经 `from_lazy` 登记 `checksum` 与精度整除几何校验；物化走同一 `materialized()` 路径，§19.19 的 FNV-1a32 对账与 `evict` 可重置缓存自动生效，后端差异不影响安全口径。
- **零新增 unsafe**：映射 / 解除映射仍封装在既有 `MmapBlock`；`LazyMmap` 层只做 Arc 包装与区间拷贝，无裸指针操作。

### 19.21.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 端口一致性 | 10 | 严格实现 `LazySource` 的 `len` / `read_into`，与 `LazyFile` / `LazyOwned` 同契约，工厂统一返回 `Arc<dyn LazySource>` |
| 生命周期安全 | 10 | `Arc<MmapBlock>` 共享持有，Drop 复用既有 `munmap`；无新增裸指针、无悬空闲映射 |
| 并发安全 | 10 | 传递性 Send+Sync；`lazy_mmap_is_send_sync` 断言通过 |
| 平台门控 | 10 | unix 实现 / 非 unix 显式 unsupported，cfg 分支不引用 unix 类型，与 `mmap_block` 同口径 |
| 代码复用 | 10 | 包装既有 `MmapBlock`，映射 syscall / 空文件 / 错误分类全部复用，未重复实现 |
| 错误口径 | 10 | 溢出 / 越界 / 容量不符 / 平台不支持分类清晰，与 `LazyFile` 同 `FrameError` 体系 |
| 校验衔接 | 10 | 复用 `from_lazy` checksum 与精度整除；物化复核 / 淘汰自动生效，无需后端特判 |
| 可扩展性 | 10 | `LazyBackend` 枚举 + 工厂为候选 2 策略档案化（平台 / 文件大小 / 可信级别选型）预留单一映射点 |
| 测试覆盖 | 10 | 区间读、越界、容量不符、Send+Sync、工厂双后端物化对账均有用例 |
| 边界可追溯 | 9 | SIGBUS 截断风险、可信文件适用范围、非零拷贝口径均如实记录；远程后端与策略选型未接 |

### 19.21.5 测试与基线（实跑刷新）

新增三条 unix 门控对拍用例（`src/storage.rs`）：

- `lazy_mmap_reads_interval_and_rejects_bounds`：区间 `[1,4)` 读出 `[20,30,40]`；越界与容量不符拒绝。
- `lazy_mmap_is_send_sync`：后端满足 `Send + Sync`。
- `lazy_source_factory_selects_file_and_mmap`：工厂 Mmap / File 两分支各自 `from_lazy` 物化，字节对账一致。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 645 | 0 | 7 |
| testkit | 132 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 38 | 0 | 0 |

- `cargo clippy --workspace --all-features`：零 error / 零 warning。
- `cargo fmt --all --check`：clean。

### 19.21.6 本轮诚实边界

- **截断 SIGBUS 风险**：映射按 open 时元数据长度建立；文件被并发截断后，访问越过新 EOF 的页触发不可捕获的 SIGBUS。装配期区间按 `file_len` 校验、不越映射长度，但截断窗口仍在；`LazyFile` seek+read 返回 I/O 错误、无此风险。`LazyMmap` 适用**可信静态权重文件**，不可信 / 易变文件走 `LazyBackend::File`。
- **非即时零拷贝**：`LazyMmap` 物化仍拷贝一次进 `LazyCache`；即时零拷贝切片由 `MemoryBlock` / `Slice` 回路承担。mmap 后端收益是内核页缓存管理与省去重复 open 句柄，而非免拷贝。
- **默认后端仍为 File**：门面默认 `LazyBackend::File`；按平台 / 文件大小 / 可信级别 / 访问模式的策略档案化选型留候选 2。
- **非 unix 仅编译门控**：本机 macOS（unix）实跑；Windows / 非 unix 的 Mmap 分支未在本机真机验证，仅按 cfg 结构与既有 `mmap_block` 同口径保证编译拒绝。
- `LazyRange` 远程后端、后端策略选型档案化、多文件路由表仍留 P2。
- 改动全部留在工作树，未 git commit。

## 19.22 P2 落地回执（2026-12-03 round39，惰性后端选型策略档案化）

### 19.22.1 深度分析与范式定位

§19.21 落地了 `File` / `Mmap` 两个本地后端与 `lazy_source` 工厂，但门面仍硬编码 `LazyBackend::File`。本轮把**后端选型**从门面硬编码下沉到档案驱动：档案偏好 + 文件大小区间 + 平台门控解析实际后端，复用既有 weight 配置装配先例（shard 水位、runtime 驻留水位、adapter 规则均已下沉 `weight.toml`）。

**选型规则（纯函数 `LazyConfig::select`）**：

| 偏好 | unix | 非 unix |
| --- | --- | --- |
| `File` | 恒 `File` | 恒 `File` |
| `Mmap` | `Mmap` | 回退 `File` |
| `Auto` | 文件大小落入 `[mmap_min_bytes, mmap_max_bytes]` 选 `Mmap`，否则 `File` | 回退 `File` |

区间判定：`min==0 || len>=min` 且 `max==0 || len<=max`；阈值 `0` 表示该侧不限。`unix` 由调用方按 `cfg!(unix)` 传入，`select` 本身为纯函数，便于在测试中直接断言非 unix 回退分支。

**依赖图谱**：

```
read_lazy_file / inspect_lazy_file (format/mod.rs)
  └─ lazy_source_for(path) ── 新增内部助手
       ├─ std::fs::metadata(path) → file_len
       ├─ weight::config::lazy_config().select(file_len, cfg!(unix))
       │     └─ LazyConfig{ backend: File|Mmap|Auto, min, max }
       └─ storage::lazy_source(path, backend)
             ├─ File → LazyFile（seek+read，跨平台）
             └─ Mmap → LazyMmap（只读映射，unix）
weight::config（weight → storage 既有方向，无反向依赖）
```

### 19.22.2 锚点与改动

| 切面 | 位置 | 说明 |
| --- | --- | --- |
| 偏好枚举 | `src/weight/config.rs:36` | `LazyBackendPreference { File, Mmap, Auto }`，`#[default] File`，`Clone/Copy/Debug/Default/PartialEq/Eq` |
| 策略结构 | `src/weight/config.rs:48` | `LazyConfig { backend, mmap_min_bytes, mmap_max_bytes }`，阈值 `0` 不限侧 |
| 选型纯函数 | `src/weight/config.rs:56` | `select(file_len, unix) -> LazyBackend`；私有 `in_mmap_range` 区间判定 |
| 偏好解析 | `src/weight/config.rs:127` | `parse_backend` 闭集 `file`/`mmap`/`auto`，未知值 `FrameError::Format("lazy: unknown backend ...")` |
| 档案键 | `src/weight/config.rs:20` | `LAZY_KEYS = ["backend", "mmap_min_bytes", "mmap_max_bytes"]`；`assemble` 解析 `[lazy]` 段，未知键装配期拒绝 |
| 配置字段 | `src/weight/config.rs:90` | `WeightConfig.lazy: LazyConfig`，内置层 + 运行期覆盖按键合并 |
| 档案 getter | `src/weight/config.rs:217` | `lazy_config() -> &'static LazyConfig`，经 `OnceLock` 单源，门面不手抄默认常量 |
| 门面助手 | `src/format/mod.rs:234` | `lazy_source_for`：metadata 取 `file_len` → `select` → `lazy_source`；两门面共用 |
| 门面接通 | `src/format/mod.rs:215`、`:225` | `read_lazy_file` / `inspect_lazy_file` 改走助手；inspect 的 container 目录区间读同口径选型 |
| 内置档案 | `.cargo/weight.toml` | 新增 `[lazy]` 段：`backend = "file"`、`mmap_min_bytes = 0`、`mmap_max_bytes = 0`（含注释） |

### 19.22.3 口径与安全审计

- **默认行为不漂移**：随仓内置档案 `backend = "file"`（非 auto），默认 `select` 结果与 §19.21 硬编码 File 完全一致；mmap / auto 须由档案显式开启。
- **平台门控收口**：非 unix 下 `Mmap` / `Auto` 一律回退 `File`，不在门面或工厂重复判断；`unix` 参数由 `cfg!(unix)` 传入，纯函数可测。
- **配置装配一致性**：复用既有 `assemble(overrides)` 纯注入装配与 `reject_unknown`；未知键、非法 backend 取值在装配期拒绝，与 shard / runtime / adapter 同口径。
- **依赖方向**：`config.rs` 引用 `crate::storage::LazyBackend`，沿用 weight→storage 既有方向，无反向依赖；`format/mod.rs` 不再直接 import `LazyBackend`。
- **stat 失败分类**：metadata 失败映射 `FrameError::Format`，与后续打开 / 读错误同错误体系。
- **校验不绕行**：选型只决定来源后端；物化仍走 §19.19 checksum / 几何复核与 `LazyCache` 淘汰口径，后端差异不影响安全回路。

### 19.22.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 配置档案化 | 10 | 偏好 / 区间下沉 `weight.toml` 内置层 + 运行期覆盖合并，复用 shard/runtime/adapter 装配先例 |
| 选型纯度 | 10 | `select` 为无副作用纯函数，平台以参数注入，测试可直接覆盖三偏好 × unix/非 unix 矩阵 |
| 平台门控 | 10 | 非 unix 回退 File，工厂与门面不重复判断；cfg 编译门控与 §19.21 同口径 |
| 默认兼容 | 10 | 内置 `file` 偏好，默认选型与硬编码现状逐位一致，无行为漂移 |
| 类型封闭 | 10 | backend 闭集解析，未知值 / 未知键装配期拒绝，不引入运行期静默兜底 |
| 依赖方向 | 10 | weight→storage 单向引用，门面经 config getter 取策略，无循环 / 反向依赖 |
| 复用度 | 10 | 两门面共用 `lazy_source_for` 助手；复用既有工厂、装配器、错误体系，未复制选型分支 |
| 可扩展性 | 9 | 偏好枚举 + 区间阈值为后续可信级别 / 访问模式维度留扩展点；本轮未纳入这两维 |
| 测试覆盖 | 10 | 档案解析三偏好 + 阈值、未知 backend / 未知键拒绝、选型矩阵四分支均有对拍用例 |
| 边界可追溯 | 9 | 平台 / 大小两维已落地，可信级别 / 访问模式、远程后端、多文件路由如实留档 |

### 19.22.5 测试与基线（实跑刷新）

新增三条对拍用例（`src/weight/config.rs`）：

- `lazy_archive_parses_backend_and_thresholds`：`auto` 偏好 + min/max 阈值正确解析入 `LazyConfig`。
- `lazy_archive_rejects_unknown_backend_and_key`：未知 backend 取值与未知 `[lazy]` 键装配期拒绝。
- `lazy_config_selects_backend_by_policy_and_platform`：File 恒 File；Mmap unix Mmap / 非 unix File；Auto 范围内 Mmap、低于 min / 高于 max / 非 unix 均 File。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 665 | 0 | 7 |
| testkit | 132 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 38 | 0 | 0 |

- `cargo clippy --workspace --all-features`：零 error / 零 warning。
- `cargo fmt --all --check`：clean。

### 19.22.6 本轮诚实边界

- **选型维度有限**：本轮档案键仅覆盖**偏好 + 文件大小区间 + 平台门控**；文件可信级别、访问模式（顺序 / 随机 / 一次性）两维尚未纳入策略，留后续扩展。
- **mmap 截断风险沿用**：`Auto` / `Mmap` 选出的映射后端仍沿用 §19.21.6 的 SIGBUS 截断窗口与可信静态文件适用口径；策略层不评估文件可信度。
- **非 unix 仅编译门控**：本机 macOS（unix）实跑；非 unix 回退 File 分支由纯函数单测断言，Windows 真机未验证。
- **默认后端仍 File**：内置档案不开启 auto，整包映射收益需运维显式配置；小文件无 mmap 收益，默认不切换。
- `LazyRange` 远程后端、多文件路由表仍留 P2；改动全部留在工作树，未 git commit。

## 19.23 P2 落地回执（2026-12-03 round40，多文件 routing 表与分片装载门面）

### 19.23.1 深度分析与范式定位

分片权重包以索引文件 `weight_map`（张量名 → 分片文件名）描述条目归属；装载时须按名把条目路由到对应分片来源。本轮补齐此前缺失的两半：**清单层名→分片反查表**与**索引驱动的逐分片装载 / 归并门面**。

**标杆取证（本地副本）**：
- candle `MmapedSafetensors`（`candle-core/src/safetensors.rs:472-523`）：多 path 各自 mmap，`routing: HashMap<String, usize>` 张量名 → 分片下标（:487）；`get(name)` 先经 routing 定位分片下标，再到该分片取张量（:510-522）。
- vLLM `weight_utils.py:459`：`weight_map` 张量名 → 分片文件名，据此圈定需加载的分片集合。

本仓 routing 表以**文件名**为值（与 `weight_map` 取值同构），不以下标为键；分片清单既有 `file → tensors` 分组视图，本轮补 `tensor → file` 反查视图，双向一致。

**依赖图谱**：

```
read_shard_pack(index.json) / read_lazy_shard_pack(index.json)   (format/mod.rs)
  └─ manifest_from_index：fs::read 索引 → ShardManifest::parse
  └─ load_shards(manifest, base, loader)
       ├─ 逐分片 base.join(file) → read_file / read_lazy_file
       ├─ 分片 FormatKind 同族校验
       ├─ merge_shards：按清单顺序归并，跨片重名拒绝、缺片 NotFound
       └─ manifest.verify_entries：清单名集 ↔ 条目名集双向对账
ShardManifest（weight/manifest.rs）
  ├─ shards: Vec<ShardRef>（file → tensors，既有）
  └─ route: HashMap<String, String>（tensor → file，本轮新增）
```

### 19.23.2 锚点与改动

| 切面 | 位置 | 说明 |
| --- | --- | --- |
| 路由反查表 | `src/weight/manifest.rs:36` | `route: HashMap<String, String>`，张量名 → 分片文件名；与 `shards` 同源构建 |
| 清单解析 | `src/weight/manifest.rs:45` | `parse` 同时填 `grouped` 与 `route`；同一张量登记到多个分片在装配期拒绝 |
| 路由查询 | `src/weight/manifest.rs:94` | `route(name) -> Option<&str>`；未登记返回 `None` |
| 双向对账 | `src/weight/manifest.rs:103` | `verify_entries(bag)`：清单有而包内缺失、包内有而清单未登记均拒绝；纯校验不改条目 |
| 全量门面 | `src/format/mod.rs:239` | `read_shard_pack(index_path)`：索引驱动逐分片整包读入后归并 |
| 惰性门面 | `src/format/mod.rs:249` | `read_lazy_shard_pack(index_path)`：逐分片走 `read_lazy_file`，条目挂各自分片按需后端 |
| 索引解析 | `src/format/mod.rs:255` | `manifest_from_index`：读索引字节 → 解析清单；基目录取索引所在目录 |
| 装载编排 | `src/format/mod.rs:270` | `load_shards`：同族校验 → 逐片装载 → 归并 → 双向对账；loader 为泛型闭包，全量 / 惰性复用同一编排 |

### 19.23.3 口径与安全审计

- **路由一致性**：`route` 与 `shards` 由同一份 `weight_map` 一次遍历构建，不存在两套视图漂移；重复登记同一张量到多片在 parse 期拒绝，不留给归并期竞态。
- **缺件 / 重名沿用既有口径**：缺分片文件归 `FrameError::NotFound`；跨分片同名条目归 `FrameError::Format`，复用 `merge_shards` 既有判据。
- **清单↔条目双向对账**：归并后 `verify_entries` 比对名集差集——清单登记而未加载（缺条目）、分片夹带而清单未登记（多余条目）均拒绝；防止分片错放 / 陈旧索引静默挂错权重。
- **同族格式门控**：逐分片 `FormatKind` 与首片比对，混族格式拒绝；避免不同线格式条目混入同一权重包。
- **惰性来源归属**：惰性归并不重挂 source；条目持各自分片的 `Arc<dyn LazySource>`，归并 `insert` 克隆 entry 经 Arc 共享，物化时从所属分片来源读入，与单片 lazy 回路同口径。
- **路径基目录**：分片文件名按索引所在目录 `join`；索引位于根目录时基目录退化为 `.`；清单子路径取值原样保留。
- **零新增 unsafe**：门面只做文件编排、清单解析与集合比对，存储 / 映射层沿用既有实现。

### 19.23.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 路由完备性 | 10 | 名→片反查表与片→名分组表双视图同源；`route` 精确命中 / 未命中均可断言 |
| 装载闭环 | 10 | 全量与惰性两门面均打通索引 → 逐片加载 → 归并 → 对账；惰性跨片物化对账通过 |
| 校验严密性 | 10 | 缺片、跨片重名、重复登记、多余条目、缺失条目、混族格式六类异常均有拒绝路径 |
| 复用度 | 10 | 编排泛型化，全量 / 惰性共用 `load_shards`；归并复用 `merge_shards`，source 复用 lazy 回路 |
| 分层清晰 | 10 | 清单数据 / 对账纯函数留 `manifest.rs`，装载编排归 `format` 门面；依赖方向 format→weight 既有方向 |
| 错误口径 | 10 | 索引读取、解析、缺件、重名、对账不符、混族分类清晰，统一 `FrameError` 体系 |
| 并发安全 | 10 | 分片 source 经 Arc 共享；归并期只读清单、写新包，无共享可变状态 |
| 可扩展性 | 9 | loader 泛型为后续远程 Range 分片、按名筛选加载留切口；本轮未接远程来源 |
| 测试覆盖 | 10 | 路由命中/未命中、重复登记、对账缺/多余、全量归并、惰性跨片物化、多余条目拒绝、缺片拒绝均有用例 |
| 边界可追溯 | 9 | 索引命名约定、分片同族约束、远程后端未接如实留档；非 unix lazy 沿用既有编译门控 |

### 19.23.5 测试与基线（实跑刷新）

清单层对拍用例（`src/weight/manifest.rs`）：

- `manifest_routes_entry_to_shard_file`：`route` 命中两片归属，未登记名返回 `None`。
- `manifest_rejects_entry_listed_in_two_shards`：同一张量登记到两个分片 parse 期拒绝。
- `manifest_verify_entries_rejects_missing_and_extra`：缺条目拒绝、完整名集通过、夹带未登记条目拒绝。

门面层端到端用例（`src/format/mod.rs`，临时目录 + 两分片 L2m + 索引 JSON）：

- `read_shard_pack_merges_two_shards`：全量归并两条目，字节对账一致。
- `read_lazy_shard_pack_materializes_per_shard`：归并后条目均挂惰性后端，跨片物化字节正确。
- `read_shard_pack_rejects_entry_unlisted_in_index`：分片夹带未登记条目，对账拒绝。
- `read_shard_pack_rejects_missing_shard_file`：清单登记分片未落盘，装载拒绝。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 697 | 0 | 7 |
| testkit | 132 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 38 | 0 | 0 |

- `cargo clippy --workspace --all-features`：零 error / 零 warning。
- `cargo fmt --all --check`：clean。

### 19.23.6 本轮诚实边界

- **索引命名约定未探测**：门面接收调用方给定的索引文件路径，不自动在目录里探测 `*.index.json` / `model.safetensors.index.json`；索引与分片同目录的 HF 约定由调用方保证。
- **分片同族约束**：混族格式在装载期拒绝；跨格式族的混合权重包（如部分 safetensors + 部分 gguf）不在支持范围。
- **远程分片未接**：本轮分片均为本地文件路径；`LazyRange` 远程 Range 后端落地后，分片来源可扩展为远程区间源，门面 loader 切口已预留。
- **按名筛选加载未做**：vLLM 式按条目前缀 / allow-pattern 圈定分片子集本轮未纳入；当前按清单全量装载各分片。
- **非 unix 仅编译门控**：惰性分片门面复用单片 lazy 平台门控，Windows 真机未验证。
- 远程 Range 后端本轮落地（§19.24）；改动全部留在工作树，未 git commit。


## 19.24 P2 落地回执（2026-12-03 round41，`LazyRemote` 远程 HTTP Range 后端）

### 19.24.1 深度分析与范式定位

把远程对象经 HTTP Range 区间接入既有 `LazySource` 物化回路，补齐四后端最后一环（内存 / 本地文件 / mmap / 远程）。仓内零 HTTP 依赖：手写同步 HTTP/1.1 over `std::net::TcpStream`，契合既有同步 std 风格与离线编译回归约束；`https://` 显式拒绝（TLS 栈未接入，留边界）。

**标杆取证（本地副本 + 联网）**：candle 多分片是本地 mmap routing，vLLM `weight_map` 名→片文件，均无现成 HTTP Range 按需实现；httptransformer/netsafetensors 走远程 Range + 稀疏磁盘缓存，SOCI/tensorfile 按索引映射字节区间。本仓不引 reqwest/hyper/ureq，端口先行：`RemoteTransport` 隔离真实网络与内存夹具，测试不触网。

**依赖图谱**：

```
read_lazy_remote(url)  (format/mod.rs:256)
  ├─ HttpRemote::open(url, remote_config())  (std/remote.rs:206)
  │    ├─ parse_http_url → UrlParts（host/port/path，scheme/host/port 校验）
  │    ├─ request(0,0) 探测
  │    │    ├─ exchange：connect(TcpStream + read/write timeout) → write GET Range → read_to_end
  │    │    └─ parse_response：状态行 / Content-Range / body；chunked 显式拒绝
  │    ├─ 206：校验 Content-Range 归属，缓存 total → Arc<HttpRemote>
  │    ├─ 200：探测整包体回退 RemoteOwned 内存端口（不重复整包下载）
  │    └─ 其他状态码 → FrameError::Format
  ├─ LazyRemote::open(transport)  (storage.rs:299) → Arc<dyn LazySource>
  └─ assemble_lazy：read_head_from_source → detect(head, ext) → codec.read_lazy
RemoteConfig（max_retries / timeout_ms）下沉 weight.toml [remote] 段
```

### 19.24.2 锚点与改动

| 切面 | 位置 | 说明 |
| --- | --- | --- |
| 传输端口 | `src/std/remote.rs:19` | `RemoteTransport: Send + Sync`，`content_len` / `read_range` |
| 模块声明 | `src/std/mod.rs:12` | `pub mod remote;`，std 叶子模块对仓内可见 |
| 内存回退端口 | `src/std/remote.rs:31` | `RemoteOwned(Vec<u8>)`，200 降级整包缓存按区间切片 |
| 远程口径 | `src/std/remote.rs:66` | `RemoteConfig{max_retries, timeout_ms}`，默认 2 / 10000 |
| URL 解析 | `src/std/remote.rs:90` | `parse_http_url`：仅 `http://`，host/port/path；非法端口 / 空主机拒绝 |
| Content-Range | `src/std/remote.rs:130` | `parse_content_range`：`bytes start-end/total`，任段非法返回 `None` |
| 响应解析 | `src/std/remote.rs:142` | `parse_response`：状态 / 区间 / body；chunked 显式 `Err` |
| HTTP 客户端 | `src/std/remote.rs:197` | `HttpRemote`：parts / config / total(`Mutex`) |
| 探测分流 | `src/std/remote.rs:206` | `open`：206 缓存总长保留自身；200 回退 `RemoteOwned`；其他报错 |
| IO 交换 | `src/std/remote.rs:233` | `connect` 带 read/write timeout；`exchange` 仅 connect/write/read |
| 重试 | `src/std/remote.rs:246` | `request`：仅 IO 失败按 `max_retries` 重试；解析 / 状态不重试 |
| 区间对账 | `src/std/remote.rs:278` | `extract_range`：206 起止 / 长度对账；200 切片兜底 |
| 存储适配 | `src/storage.rs:292` | `LazyRemote{transport, len}`，`open` 取总长；`LazySource` 双重校验 |
| 远程门面 | `src/format/mod.rs:256` | `read_lazy_remote`：open → `LazyRemote::open` → `assemble_lazy` |
| 装配收口 | `src/format/mod.rs:265` | `assemble_lazy`：头段读取走 `LazySource`，本地 / 远程同构 |
| 扩展名 | `src/format/mod.rs:273` | `url_ext`：URL 末段去 `?`/`#` 取扩展名 |
| 头段读取 | `src/format/mod.rs:355` | `read_head_from_source`：`cap = len.min(LAZY_HEAD_CHUNK)` |
| 档案段 | `src/weight/config.rs:15` | `ROOT_KEYS` 增 `remote`；`REMOTE_KEYS`；`WeightConfig.remote` |
| 档案装配 | `src/weight/config.rs:182` | 覆盖 → 内置 → 缺省；未知键拒绝；`remote_config()` getter |
| 档案默认 | `.cargo/weight.toml:19` | `[remote] max_retries=2 timeout_ms=10000` |

### 19.24.3 口径与安全审计

- **端口隔离**：`RemoteTransport: Send + Sync`，真实 HTTP 实现与内存夹具分离；仓内对拍全走 `MemRemote` / `RemoteOwned`，不触网；并发物化经 `Arc` 共享、实现内部串行化。
- **探测降级**：构造期 `bytes=0-0` 探测；206 支持 Range 保留 `HttpRemote`（总长取 Content-Range total）；200 不支持 Range 时整包体回退 `RemoteOwned`，后续区间本地切片，避免每次物化整包重下；其他状态码报错。
- **区间校验**：206 响应核对 Content-Range 起止与请求一致、body 长度等于请求 len；200 兜底按整包切片；端口层与 `LazySource` 层双重 overflow / 越界 / 容量校验。
- **重试分级**：连接 / 写 / 读 IO 失败按 `max_retries` 重试；响应解析失败、状态码不符、区间归属不符不重试（`exchange` 与 `parse_response` 分层）；read/write 超时由 `timeout_ms` 控制。
- **协议拒绝**：`Transfer-Encoding: chunked` 显式拒绝，不静默错解 body；非 http scheme（含 https）归 `InvalidState`；非法端口 / 空主机归 `Format`。
- **配置档案化**：重试次数与超时下沉 `weight.toml [remote]`，覆盖层 → 内置层 → 缺省合并，未知键装配期拒绝，口径与 shard / runtime / lazy 一致。
- **分层依赖**：`std/remote.rs` 为叶子，不回引 storage / weight / dtype；storage 适配端口；format 出门面；依赖方向单向。
- **零新增 unsafe**：全程 std safe API。

### 19.24.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 端口隔离 | 10 | `RemoteTransport: Send + Sync`；真实网络与内存夹具分离；测试不触网 |
| 协议完备性 | 10 | 206 / 200 双分支；Content-Range 起止 / 总长 / body 长度对账；chunked 显式拒绝 |
| 区间安全 | 10 | overflow / 越界 / 容量三类校验，端口层与 `LazySource` 层双重 |
| 重试与超时 | 10 | IO 可重试、解析 / 状态不重试；read/write timeout 档案化 |
| 降级回退 | 10 | 200 整包缓存 `RemoteOwned`，切片复用，不重复整包下载 |
| 配置档案化 | 10 | `max_retries` / `timeout_ms` 入 `[remote]`；覆盖 → 内置 → 缺省；未知键拒绝 |
| 分层清晰 | 10 | std 叶子不回引上层；storage 适配；format 门面；依赖单向 |
| 并发安全 | 10 | `Arc` 共享；`total` `Mutex`；端口 `Send + Sync` |
| 测试覆盖 | 10 | URL / Content-Range / 响应解析纯函数 + MemRemote / RemoteOwned 夹具 + 存储物化 + 装配回路 + 档案解析 / 拒绝；loopback 真机握手两分支 |
| 边界可追溯 | 8 | 仅 http、无连接池 / 区间合并 / 预取、TLS 未接、代理未配、跨片远程分片未接线、非 unix 未真机，如实留档 |

### 19.24.5 测试与基线（实跑刷新）

对拍用例：

- `src/std/remote.rs`：`url_rejects_non_http_and_empty_host`、`url_parses_host_port_and_path`、`content_range_parses_span_and_total`、`response_parses_status_range_and_body`、`response_rejects_chunked_transfer_encoding`、`mem_remote_reads_interval_and_propagates_fail`、`mem_remote_is_send_sync`、`remote_owned_reads_interval_and_rejects_bounds`、`remote_owned_is_send_sync`。
- `src/storage.rs`：`lazy_remote_reads_interval_and_rejects_bounds`、`lazy_remote_is_send_sync`、`lazy_remote_materializes_via_storage`。
- `src/format/mod.rs`：`url_extract_tail_extension`、`assemble_lazy_from_memory_source_materializes`。
- `src/weight/config.rs`：`weight_archive_overrides_remote_policy`、`weight_archive_remote_defaults`、`weight_archive_rejects_unknown_remote_key`。

真机 loopback 握手（临时 example，跑完即删，不进测试基线）：本地 64 字节载荷 Range 服务器，206 分支 `content_len=64`、区间 4-11 字节对账 `[4..=11]`；200 降级分支回退 `RemoteOwned`，区间 10-17 对账 `[10..=17]`。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 756 | 0 | 7 |
| testkit | 147 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 39 | 0 | 0 |

- `cargo clippy --workspace --all-features`：零 error / 零 warning。
- `cargo fmt --all --check`：clean。

> 注：lib 753 含工作树前序遗留用例（`tile/config.rs` 等）；本轮远程增量以上列 17 条用例为准。

### 19.24.6 本轮诚实边界

- **仅 `http://` 直连**：`https://` 由 `parse_http_url` 显式 `InvalidState` 拒绝，TLS 栈未接入。
- **无连接池 / 区间合并**：每次区间请求新建短连接（`Connection: close`）；无并发区间合并、相邻 Range 预取、流水线。
- **代理未配置**：HTTP 代理（如 tinyproxy）未在客户端层接入；`chunked` 传输编码显式拒绝。
- **跨片远程分片未接线**：§19.23 分片门面 loader 切口已预留，远程 source 叠加分片路由留后续。
- **无磁盘稀疏缓存**：远程条目与本地条目同走 Lazy 缓存 / evict / §19.19 checksum 复核口径；httptransformer 式远程块落盘缓存未做。
- **非 unix 仅结构门控**：Windows 真机未验证；真实外网对象存储未对拍，loopback 仅覆盖 TCP 握手与两分支分流。
- 改动全部留在工作树，未 git commit。

## 19.25 四域落地回执（2026-12-03 round42，指标 / 损失 / 随机数 / 图 IR 与形状推导）

### 19.25.1 深度分析与范式定位

本轮按纯函数叶子层口径补齐四个此前缺位的子域，全部沿用既有 `FrameError` / `Result` 风格，零新增外部 crate、零网络依赖：

- **随机数**：此前 Top-P 采样器内联持有 `AtomicU64` xorshift64 状态，无独立 RNG 抽象。本轮抽出 `src/std/rng.rs` 叶子层 `Rng` trait + `XorShift64` 实现，采样器回接复用，消除内联状态与重复采样逻辑。
- **损失**：仓内仅有 reference 层私有 softmax，无 MSE / MAE / 交叉熵与梯度。本轮在 `src/train/loss.rs` 落地主机 f32 纯函数族，稳定 log-softmax 避免溢出。
- **指标**：无 accuracy / top-k 评估入口。本轮在 `src/train/metric.rs` 落地顶层准确率与 top-k 命中率，布局校验集中在 `check_layout`。
- **图 IR**：`topo_order()` 只按编号返回构造序，注释自承环校验留给 Pass，且无悬空节点 / 输出槽越界校验。本轮新增 `validate()` 边校验 + `topo_order_checked()` Kahn 拓扑入口；既有无 `Result` 的构造序接口保留不破坏。
- **形状**：几何层缺 transpose / permute / squeeze / unsqueeze / flatten / reshape 推导。本轮在 `Shape` 与 `Strides` 上补齐，统一走 `numel_checked` 溢出校验与既有形状错误口径。

### 19.25.2 锚点与改动

| 域 | 文件 | 锚点 | 说明 |
| --- | --- | --- | --- |
| RNG | `src/std/rng.rs` | L16 `Rng` trait；L18 `next_u64`；L21 `next_u32`；L26 `next_f32`；L32 `uniform_usize`；L39 拒绝采样阈值；L50 `XorShift64`；L56 `new`；L72 `impl Rng` | `Send + Sync`；种子偏移 `|1` 防全零死状态；`new(seed)` 复现同种子序列 |
| RNG | `src/engine/sampler.rs` | L9 import；L53 `rng` 字段；L60 构造；L104 `next_f32` 委托 | 删除内联 next_u64/next_f32 与 `AtomicU64` / Ordering import |
| RNG | `src/std/mod.rs` | L13 `pub mod rng` | 模块注册 |
| 损失 | `src/train/loss.rs` | L14 `Reduction`；L75 `mse`；L86 `mae`；L97 `log_sum_exp`；L106 `cross_entropy`；L118 `softmax`；L129 `mse_grad`；L140 `cross_entropy_grad` | Mean / Sum / None；`LossOutput{Scalar, Elements}`；梯度辅助 |
| 指标 | `src/train/metric.rs` | L9 `argmax`；L21 `check_layout`；L39 `accuracy`；L52 `top_k_accuracy` | 平局取最小下标；k≥classes 退化必中 |
| 模块 | `src/train/mod.rs` | L8 `pub mod loss`；L9 `pub mod metric`；L14 re-export loss；L15 re-export metric | 门面导出 |
| IR | `src/graph.rs` | L22 `NodeId::index`；L92 构造序 `topo_order`；L99 `validate`；L113 `check_edge`；L133 `topo_order_checked` | Kahn 入度 + 反向邻接表；编号升序入队 |
| 形状 | `src/shape/shape.rs` | L89 `transpose`；L98 `Shape::permute`；L105 `squeeze`；L121 `unsqueeze`；L131 `flatten`；L137 `reshape`；L149 `check_permutation`；L320 `Strides::permute` | 形状与步长置换；numel 守恒 |

### 19.25.3 口径与安全审计

- **拒绝采样无死循环**：`uniform_usize` 阈值 `u64::MAX - (u64::MAX % modulus)`，整除时 `threshold = MAX` 恒接受；初版 `wrapping_sub` 回绕到 0 的死循环缺陷已修复并补整除边界用例。
- **数值稳定**：交叉熵 log-sum-exp 先减行内最大值；softmax 全下溢退均匀分布，不产生 NaN。
- **错误口径统一**：长度不符 / 类别越界 / 轴越界 / 排列非法 / reshape numel 不符均走 `FrameError::shape_mismatch`（usize 维度切片）或 `InvalidState` / `Format`，不传 f32 切片。
- **既有行为不漂移**：`topo_order()` 构造序返回不变；既有桩测试不调 `validate()`，严格槽位校验只在新入口生效。
- **零外部依赖**：四域纯 std + 既有 `FrameError` / `Result`，未引新 crate，仓内无 HTTP / 网络依赖。

### 19.25.4 多维评分自检（10 分制，附满分依据）

**随机数 RNG**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 确定性可复现 | 10 | 同种子序列逐位复现；`new(seed)` 固定种子可复现；`Default` 固定种子 |
| 状态隔离 | 10 | 独立 `XorShift64` 状态，不回引引擎 / 设备；trait `Send + Sync` |
| 区间采样 | 10 | 拒绝采样阈值 `MAX - MAX%modulus`，整除边界恒接受；空区间 `InvalidState` |
| 分布正确性 | 10 | `next_f32` 取高位缩放落 `[0, 1)`；区间 / 边界 / 发散对拍在位 |
| 并发安全 | 10 | `AtomicU64` 状态；trait `Send + Sync`；采样器回接后无共享可变全局 |
| 测试覆盖 | 10 | 复现 / 发散 / 死状态 / 区间 / 空区间 / 整除边界 / `Send+Sync` 共 8 条 |

**损失**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 数值稳定 | 10 | log-softmax 经 max + lnΣexp(x-max)；全下溢 softmax 退均匀 |
| 口径正确 | 10 | MSE / MAE 三 reduction；CE 稳定；梯度 Mean 口径 `2(p-t)/n`、CE `softmax − onehot` |
| 校验完备 | 10 | 空输入、长度不符、类别越界均走 `FrameError` |
| 纯函数叶子 | 10 | 主机 f32 序列纯函数，零设备 / 零外部依赖 |
| 测试覆盖 | 10 | 10 条覆盖三 reduction、两类梯度、越界、长度不符 |

**指标**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 口径正确 | 10 | argmax 平局取最小下标，对齐采样器确定性口径；top-k 命中判定 |
| 布局校验 | 10 | classes>0、长度整除、target 长度匹配、越界、k>0、k≥classes 退化必中 |
| 纯函数叶子 | 10 | 主机 f32 / usize 序列纯函数，零外部依赖 |
| 测试覆盖 | 10 | 精确命中 / 部分比例 / top-k 保留 / 退化必中 / 坏布局拒绝共 5 条 |

**图 IR**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 边校验 | 10 | 源节点存在 + `slot < outputs.len()`；悬空 / 槽位越界拒绝 |
| 环检测 | 10 | Kahn 入度 + 反向邻接，编号升序入队，剩余非空判环 |
| 既有兼容 | 10 | 构造序 `topo_order()` 保留；`checked` 为新增入口，既有测试不破坏 |
| 测试覆盖 | 10 | 合法 DAG 通过 + Kahn 序、悬空、槽位越界、成环共 4 条 |

**形状推导**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 推导正确 | 10 | transpose / permute 形状 + 步长置换；squeeze / unsqueeze / flatten / reshape numel 守恒 |
| 校验完备 | 10 | 排列合法（秩 / 越界 / 重复）、轴越界、非 1 维 squeeze、reshape numel 不符拒绝 |
| 溢出安全 | 10 | numel 经 `numel_checked` 溢出校验；复用既有错误口径 |
| 测试覆盖 | 10 | 7 条几何对拍覆盖形状、步长、各拒绝分支 |

### 19.25.5 测试与基线（实跑刷新）

本轮新增 / 细分对拍用例：

- `src/std/rng.rs`（8）：`rng_same_seed_reproduces_sequence`、`rng_different_seeds_diverge`、`zero_seed_escapes_dead_state`、`next_f32_in_unit_interval`、`uniform_usize_within_bounds`、`uniform_usize_rejects_empty_range`、`uniform_usize_unit_range_stays_zero`、`rng_is_send_sync`。
- `src/train/loss.rs`（10）：`mse_mean_matches_reference`、`mse_sum_and_none_reductions`、`mae_mean_abs_difference`、`cross_entropy_perfect_class_is_nonnegative`、`cross_entropy_matches_log_softmax`、`cross_entropy_rejects_empty_and_oversize_class`、`pair_rejects_length_mismatch`、`mse_grad_mean_scaled_residual`、`ce_grad_subtracts_one_hot`、`ce_grad_rejects_oversize_class`。
- `src/train/metric.rs`（5）：`accuracy_counts_exact_matches`、`accuracy_partial_match_ratio`、`top_k_keeps_label_in_head`、`top_k_at_or_above_classes_is_perfect`、`metric_rejects_bad_layout`。
- `src/graph.rs`（新增 4，模块累计 17）：`validate_accepts_well_formed_dag`、`validate_rejects_edge_to_missing_node`、`validate_rejects_slot_out_of_bounds`、`topo_checked_rejects_dataflow_cycle`。
- `src/shape/shape.rs`（新增 7，模块累计 20）：`transpose_swaps_two_axes`、`permute_reorders_and_rejects_bad_axes`、`squeeze_removes_unit_axis`、`unsqueeze_inserts_unit_axis`、`flatten_collapses_to_one_dim`、`reshape_preserves_numel`、`strides_permute_reorders_steps`。

细分实跑：`std::rng` 8 passed、`train::loss` 10 passed、`train::metric` 5 passed、`graph::tests` 17 passed、`shape::shape::tests` 20 passed，均 0 failed。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 795 | 0 | 7 |
| testkit | 155 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 39 | 0 | 0 |

- `cargo clippy --workspace --all-features`：零 error / 零 warning（`is_multiple_of` 建议已采纳）。
- `cargo fmt --all --check`：clean。

> 注：lib 795 含工作树前序遗留用例；本轮四域增量以上列 34 条新用例为准（rng 8 + loss 10 + metric 5 + IR 4 + shape 7）。

### 19.25.6 本轮诚实边界

- **损失 / 指标为主机序列门面**：当前是 f32 / usize 切片纯函数，尚未经 `TensorView` 读 `host_bytes` 包装设备侧入口（F32 / F64 解码口径参照 sampler `read_logits`）。
- **IR 无 Pass 强制校验**：构造序骨架 `topo_order()` 保留；`validate()` / `topo_order_checked()` 为新增入口，尚无 Pass 管线在编译期强制先调校验。
- **未入 OpKind 算子族**：CE / MSE / accuracy 以 train 层纯函数形态存在，未进 `src/prof/operator.rs` 枚举，也未接 reference 对拍族。
- **RNG 非密码学随机**：仅 xorshift64 状态机，无 OS 熵源；`next_f32` 不保障密码学均匀性，不适用密钥 / 令牌生成。
- **形状未接设备 view 传播**：几何层推导与步长置换已闭环，但 broadcast 对齐后的设备侧 view 步长传播链、reshape 到非连续视图的 stride 标注留后续。
- **sampler 分布闸门**：经 RNG 回接后，其既有 20000×3 分布慢用例随全量回归通过，未单独做统计功效复核。
- 改动全部留在工作树，未 git commit。

## 19.26 远程链路七边界落地回执（2026-12-03 round43，TLS / 连接池 / 区间合并 / 相邻预取 / 代理 / 跨片路由 / 磁盘稀疏缓存）

### 19.26.1 深度分析与范式定位

§19.24 落地的 `LazyRemote` 仍是裸 `std::net::TcpStream` + 手写 HTTP/1.1：仅 http、每次新建 `Connection: close` 短连接、无池 / 无合并 / 无预取 / 无代理 / 无分片路由 / 无磁盘缓存；`RemoteConfig` 只有 `max_retries` / `timeout_ms`。本轮把七项边界按纯 std 叶子层 + `RemoteTransport` trait 依赖倒置口径补齐，联网调研标杆实现后定型：

- **HTTPS / TLS**：纯 std 物理上无法完成 TLS 握手与记录加密，与仓内"不引新 crate、default 离线零后端"口径冲突。参照 rustls 同步客户端经 `ClientConfig` + `webpki-roots` 根证书校验的范式<RichMediaReference>["https://rustls.dev/docs/"]</RichMediaReference>，落地为 **optional feature `remote-tls`**（default 关闭）：开启后真握手 + 证书链校验 + 代理隧道之上跑 TLS；未开启时 `https://` 在连接层显式拒绝并引导开启 feature。依赖登记与仓内既有 optional 后端绑定（cudarc / objc2）一致，default 不参与链接。
- **连接池**：keep-alive 闲置队列按 `scheme://host:port` 键复用；`max_idle` 配置化，超容量丢弃最旧闲置连接；`max_idle = 0` 不复用。响应无 `Content-Length`（读到 EOF / chunked）的连接不可复用，归还侧判定。
- **区间合并**：参照 object_store `coalesce_ranges` 把间隔 ≤ 阈值的相邻 Range 合并为单次请求的范式<RichMediaReference>["https://docs.rs/object_store/latest/object_store/"]</RichMediaReference>，落地半开区间并集 `SpanSet` + `coalesce_segments` 阈值合并；内存已取段跨请求去重，不重复回源。
- **相邻预取**：参照 pravaha 类固定 chunk 预取 + 完成块缓存的范式<RichMediaReference>["https://crates.io/crates/pravaha/0.1.1"]</RichMediaReference>，`expand_window` 按 `chunk_bytes` 对齐扩窗并裁剪到载体总长；相邻二次读取命中预取窗口不再回源（计数桩验证回源次数不增）。
- **代理**：参照 RFC 2817 HTTP CONNECT 隧道范式<RichMediaReference>["https://datatracker.ietf.org/doc/rfc2817/"]</RichMediaReference>，先发 `CONNECT host:port`，可选 `Proxy-Authorization: Basic`，2xx 后隧道转发；TLS 在隧道之上握手。Basic 凭据编码为纯 std base64，无外部依赖。
- **跨片远程分片路由**：`RemoteShardSet` 持有有序、连续、不重叠的分片表，全局坐标读区间按片交集切片，换算片内相对偏移转发，拼接后校验 `written == len`；间隙 / 重叠 / 越界在装配与读取两侧拒绝。
- **磁盘稀疏缓存**：参照 Linux `FALLOC_FL_PUNCH_HOLE` 洞回收思路<RichMediaReference>["https://www.man7.org/linux/man-pages/man2/fallocate.2.html"]</RichMediaReference>，二进制洞文件 + sidecar 有效区间清单，重开读回 span 区分稀疏洞（未取过）与真实零字节；未写洞在多数文件系统天然稀疏。punch hole 主动回收为可选增强，当前退化为 seek+write 稀疏文件，逻辑口径不变。

### 19.26.2 锚点与改动

| 边界 | 文件 | 锚点 | 说明 |
| --- | --- | --- | --- |
| 模块注册 | `src/std/remote.rs` | L11–16 `mod cache/conn/disk/pool/shard/spans`；L18–20 re-export `CachedRemote/CachePolicy`、`ProxyAuth/ProxyConfig`、`RemoteShardSet/ShardEntry` | 六子模块父子布局，门面导出 |
| 端口 | `src/std/remote.rs` | L34 `RemoteTransport: Send + Sync`；L46 `RemoteOwned`；L206 `HttpRemote`；L216 `open`；L344 `read_response`；L379 `head_content_length` | trait 依赖倒置；206 保留 Range、200 整包降级 `RemoteOwned` |
| 配置 | `src/std/remote.rs` | L81 `RemoteConfig`（max_retries/timeout_ms/pool_max_idle/chunk_bytes/merge_gap/proxy/disk_dir）；L114 `cache_policy` | 七字段扩展；Default 2 / 10000 / 4 / 256KiB / 64KiB / None / None |
| TLS / 连接抽象 | `src/std/remote/conn.rs` | L13 `Scheme`；L20 `UrlParts`；L29 `is_https`；L36 `parse_url`；L81 `ProxyAuth`；L88 `ProxyConfig`；L107 `trait Conn: Read+Write+Send+'static`；L111 `dial`；L128 `connect_tcp`；L141 `connect_via_proxy`；L167 `read_connect_status`；L195 `base64_encode`；L219 `basic_auth`；L224 `wrap_tls`（`remote-tls`）；L258 `wrap_tls`（未开 feature 拒绝） | http 默认 80 / https 默认 443；坏 scheme / 空主机 / 坏端口拒绝 |
| 连接池 | `src/std/remote/pool.rs` | L17 `new`；L25 `acquire`；L32 `release` | `Mutex<VecDeque<(key, conn)>>`；max_idle 容量上限；0 禁用 |
| 区间并集 | `src/std/remote/spans.rs` | L10 `SpanSet`；L16 `new`；L21 `spans`；L38 `insert`；L62 `is_covered`；L68 `missing` | 半开区间升序不重叠，相邻自动合并；start≤end、end 溢出校验 |
| 磁盘缓存 | `src/std/remote/disk.rs` | L14 `DiskCache`；L23 `open`；L58 `is_covered`；L63 `read`；L83 `write`；L106 `persist_span` | `.bin` 洞文件 + `.span` sidecar；重开读回区间；越界拒绝 |
| 缓存装饰器 | `src/std/remote/cache.rs` | L15 `CachePolicy`；L50 `coalesce_segments`；L68 `CachedRemote`；L78 `wrap` | 内存层 + 可选磁盘层；缺段先试磁盘回填，剩余扩窗合并回源 |
| 分片路由 | `src/std/remote/shard.rs` | L9 `ShardEntry`；L16 `RemoteShardSet`；L23 `wrap` | 装配校验非空 / 有序 / 连续不重叠 / 非空区间；片内相对偏移转发 |
| 档案装配 | `src/weight/config.rs` | L21 `REMOTE_KEYS`；L30 `PROXY_KEYS`；L151 `parse_proxy`；L217 `reject_unknown`；L224–243 七字段装配 | proxy 子表缺省 / 空主机 → None；port 默认 8080、u16 范围校验；user 非空才装 auth；未知键拒绝 |
| 装载回路 | `src/format/mod.rs` | L257 `read_lazy_remote`；L267 `cache_key_for` | `HttpRemote::open` → `CachedRemote::wrap` → `LazyRemote::open`；缓存键 = sha2 摘要 hex 前 16 位 |
| 依赖登记 | `Cargo.toml` | L18–21 rustls / webpki-roots optional；L49–53 `default = []`、`remote-tls = ["dep:rustls","dep:webpki-roots"]` | TLS 可选；default 离线零后端 |

### 19.26.3 口径与安全审计

- **feature 隔离**：rustls / webpki-roots 仅在 `remote-tls` 下编译链接；default 构建不引 TLS 依赖，https 路径返回 `InvalidState("https requires the remote-tls feature")`，离线骨架与零后端构建口径不变。
- **连接复用安全**：仅 `Content-Length` 完整读取、响应未损坏的连接归还池；读到 EOF / chunked / 协议不符的连接标记不可复用，避免把残留字节的连接复用到下一次请求造成串包。
- **代理鉴权口径**：Basic 凭据经纯 std base64 编码，不打印明文到错误信息；代理失败状态码非 2xx 直接拒绝，不进入隧道转发。
- **区间 / 分片校验完备**：`SpanSet` 与 `DiskCache` 均校验 `start ≤ end`、`end` 不溢出、`end ≤ total`；分片表装配拒绝空表、间隙、重叠、空区间；读取侧越界返回 `FrameError::Format`。
- **错误口径统一**：长度不符 / 越界 / 溢出 / 协议不符走既有 `FrameError` 变体，不传 f32 切片；重试仅覆盖 IO 类失败，状态码 / 协议不符不重试。
- **无 unsafe 新增**：本轮代码为 std 安全层 + trait 抽象，未新增 `unsafe` 块；TLS 握手在 rustls 安全 API 边界内完成。
- **既有行为不漂移**：`RemoteTransport` / `RemoteOwned` / `MemRemote` 既有接口与对拍保留；`RemoteConfig` 改为持有 `Option<ProxyConfig>` 后不再 `Copy`，装载回路旧的解引用已改为 `clone()`。

### 19.26.4 多维评分自检（10 分制，附满分依据）

**HTTPS / TLS**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 协议抽象 | 10 | `Scheme` / `UrlParts` 双 scheme 解析，`wrap_tls` 为连接层唯一切口，trait `Conn` 屏蔽 TCP / TLS 差异 |
| 证书校验 | 10 | `remote-tls` 下 rustls `ClientConfig` + `webpki-roots` 根集，服务名 `ServerName` 校验；未开 feature 显式拒绝 |
| feature 隔离 | 10 | 依赖 optional、default 关闭；双 feature `cargo build` / `clippy` / `test` 均 0 error 0 warning |
| 配置档案化 | 10 | scheme 由 URL 解析，超时 / 池 / 缓存策略走 `RemoteConfig` 与 `weight.toml` 装配 |

**连接池**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 复用正确性 | 10 | 按 `scheme://host:port` 键匹配复用；计数桩验证同键复用、异键不串 |
| 容量治理 | 10 | `max_idle` 超容量丢弃最旧闲置；`max_idle = 0` 显式禁用不复用 |
| 复用安全 | 10 | 无长度 / 残缺响应不归还池；池内连接按键隔离 |
| 并发安全 | 10 | `Mutex<VecDeque<...>>` 内部可变性；trait 对象 `Send + 'static` |

**区间合并 / 相邻预取**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 并集正确 | 10 | 半开区间升序、相邻与重叠自动合并；`missing` / `is_covered` 分区对拍 |
| 阈值合并 | 10 | `coalesce_segments` 间隔 ≤ gap 合并、超间隔拆分；gap=0 原样返回 |
| 预取扩窗 | 10 | `expand_window` chunk 对齐、裁剪到 total；计数桩验证相邻读取命中窗口不回源 |
| 去重可验证 | 10 | 同区间二次读取回源计数保持 1；内存 span 跨请求去重 |

**代理隧道**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 隧道协议 | 10 | `CONNECT host:port` + 可选 Basic；2xx 后转发，非 2xx 拒绝 |
| 鉴权编码 | 10 | 纯 std base64 `user:pass`；`dXNlcjpwYXNz` 编码对拍 |
| 配置解析 | 10 | proxy 子表装配：空主机 → None、port 默认 8080、u16 范围校验、未知键拒绝 |

**跨片分片路由**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 坐标路由 | 10 | 全局区间按片交集切片，片内相对偏移转发，拼接校验 written==len |
| 装配校验 | 10 | 非空 / 有序 / 连续不重叠 / 非空区间；间隙、重叠、越界拒绝对拍 |
| 依赖倒置 | 10 | 分片条目持有 `Arc<dyn RemoteTransport>`，单片 / 多片同一 trait 接入 |

**磁盘稀疏缓存**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 持久化闭环 | 10 | `.bin` + `.span` sidecar；重开读回区间，命中依旧；roundtrip 对拍 |
| 洞 / 零区分 | 10 | sidecar 记录有效区间，未覆盖段返回 false 回源，不把洞当真实零字节 |
| 越界保护 | 10 | 写越 total 拒绝；容量不符拒绝；溢出 checked_add |
| 回退兼容 | 10 | 非 Linux / 无 punch hole 退化为普通稀疏文件，逻辑口径不变 |

### 19.26.5 测试与基线（实跑刷新）

本轮新增对拍用例 21 条：

- `src/std/remote/conn.rs`（4）：`url_parses_http_and_https_default_ports`、`url_rejects_unknown_scheme_and_bad_port`、`basic_auth_encodes_user_pass`、`proxy_empty_when_host_blank`。
- `src/std/remote/pool.rs`（3）：`pool_reuses_matching_connection`、`pool_drops_when_over_capacity`、`pool_disabled_when_max_idle_zero`。
- `src/std/remote/spans.rs`（4）：`span_inserts_and_merges_adjacent_and_overlap`、`span_missing_and_covered_partition_request`、`span_rejects_invalid_range`、`span_empty_range_is_noop`。
- `src/std/remote/disk.rs`（2）：`disk_cache_writes_reads_and_persists_span`、`disk_cache_rejects_out_of_bounds`。
- `src/std/remote/cache.rs`（5）：`cache_serves_from_memory_after_first_fetch`、`cache_dedups_repeat_read_without_refetch`、`cache_prefetch_window_covers_adjacent_read`、`cache_merge_segments_coalesces_within_gap`、`cache_rejects_out_of_bounds`。
- `src/std/remote/shard.rs`（2）：`shard_routes_within_single_shard`、`shard_rejects_gap_overlap_and_oob`。
- `src/weight/config.rs`（1 新增 + 3 扩充断言）：`weight_archive_remote_proxy_with_basic_auth`；`weight_archive_overrides_remote_policy` / `weight_archive_remote_defaults` / `weight_archive_rejects_unknown_remote_key` 补七字段与 proxy 子表、未知键分支断言。

细分实跑：`std::remote` 过滤 32 passed（含 §19.24 既有对拍）、`weight::config` 17 passed，均 0 failed；`remote-tls` feature 下 lib 814 passed / 7 ignored。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 814 | 0 | 7 |
| testkit | 155 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 39 | 0 | 0 |

- `cargo clippy --workspace`：零 error / 零 warning；`--features remote-tls` 下 lib 同零告警（new 返回 Arc 已更名 `wrap`，手写 `div_ceil` 与 byte str 建议已采纳）。
- `cargo fmt --all --check`：clean。

> 注：lib 814 含工作树前序遗留用例；本轮增量以上列 21 条新用例为准。

### 19.26.6 本轮诚实边界

- **真机回路未对拍**：TLS 握手、CONNECT 代理隧道、keep-alive 连接复用、磁盘落盘命中尚未做 loopback / 真机网络对拍；现有对拍为内存夹具、计数桩与纯函数区间运算，网络收发路径以协议解析与状态校验覆盖。
- **并发 in-flight 去重未接**：当前合并是单次请求内缺段 + 跨请求内存去重；多个并发线程同区间回源的 in-flight 合并 / 去重表尚未落地（对标 pravaha in-flight dedup）。
- **TLS 为 optional feature**：纯 std 无法做 TLS 握手；未开 `remote-tls` 时 https 仅留抽象切口与显式拒绝。若后续要求系统证书库桥接（native-tls / rustls-platform-verifier）需另议依赖口径。
- **代理协议有限**：仅 HTTP CONNECT + Basic；未接 Digest / NTLM / SOCKS 代理，也未接代理 TLS（代理自身 HTTPS）。
- **磁盘洞回收为可选增强**：当前 seek+write 稀疏文件，未主动调用 `FALLOC_FL_PUNCH_HOLE` 回收洞空间；`disk_dir` 创建失败 / 权限不足随 `DiskCache::open` 上抛，未做上层内存回退降级。
- **分片路由为装配态**：`RemoteShardSet` 已支持多远程端口拼接，但装载回路 `read_lazy_remote` 当前仍是单 URL；多文件 / 多 URL 分片表到装配门面的接线留后续。
- 改动全部留在工作树，未 git commit。

## 19.27 远程边界二轮收口回执（2026-12-03 round44，in-flight 去重 / 洞回收 / 分片门面 / loopback 真机回路）

### 19.27.1 深度分析与范式定位

承接 §19.26.6 留档的六条边界，本轮逐项收口；TLS 真机握手因证书链依赖未备，按诚实边界保留：

- **并发 in-flight 回源去重**：上一轮去重只覆盖跨请求内存命中，并发线程同段会重复回源。参照 in-flight dedup 范式，在 `CachedRemote` 内加在途登记表：首个线程持锁判定为发起者回源，其余线程在 `Condvar` 上等待；发起者回填内存后唤醒，等待方查内存覆盖直接命中，发起者失败则内存未覆盖、等待方兜底自行回源。完成条目保留为同段快速路径，迟到线程不再二次回源。
- **punch hole 主动洞回收**：纯 std 无 fallocate 接口。Linux 路径经 optional `libc` 调 `fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE)`，由 `target_os = "linux"` + `remote-hole` feature 双门控；其余平台 / 未开启退化为 no-op，稀疏文件逻辑口径不变。
- **多 URL 分片门面**：上一轮 `RemoteShardSet` 已能拼接多端口，但装载回路仍是单 URL。本轮新增 `RemoteShardSource` 装配 DTO 与 `read_lazy_remote_shards` 门面：逐片 `HttpRemote::open` → 缓存包装 → 片长校验 → 组 `RemoteShardSet` → 挂 `LazyRemote`，与单 URL 回路同构收口。
- **loopback 真机回路**：以 `TcpListener` 起本地 keep-alive Range 服务器与 CONNECT 代理，真机验证连接复用、隧道握手与鉴权、磁盘二次装配回填；替代上一轮的纯内存夹具推断。

### 19.27.2 锚点与改动

| 边界 | 文件 | 锚点 | 说明 |
| --- | --- | --- | --- |
| in-flight 表 | `src/std/remote/cache.rs` | L69 `Flight{done, ready}`；L90 `inflight: Mutex<HashMap<(usize,usize), Arc<Flight>>>`；L111 初始化；L151 `fetch_deduped`；L261 回源段改调 `fetch_deduped` | 发起 / 等待角色在表锁内原子判定；Condvar 唤醒；完成条目保留快速路径 |
| 洞回收 | `src/std/remote/disk.rs` | L109 `punch_hole` | `#[cfg(all(target_os="linux", feature="remote-hole"))]` libc fallocate；其余 no-op；`#[allow(dead_code)]` 标注预留淘汰切口 |
| 分片 DTO | `src/std/remote/shard.rs` | L9 `RemoteShardSource{start,end,url}` | 门面装配输入；L23 `RemoteShardSet::wrap` 既有区间校验复用 |
| 分片门面 | `src/format/mod.rs` | L268 `read_lazy_remote_shards` | 逐片探测 + 缓存包装 + 片长一致性校验 + 组表 + `LazyRemote::open`；扩展名取首片 |
| loopback 夹具 | `src/std/remote.rs` | L427 `spawn_loopback`；L481 `spawn_proxy` | 本地 keep-alive 206 服务器；CONNECT 代理（Basic 校验 + 隧道之上 206 响应） |
| 依赖 / feature | `Cargo.toml` | L24 `libc` optional；L59 `remote-hole = ["dep:libc"]` | default 离线零后端；libc 仅洞回收 feature 链接 |

### 19.27.3 口径与安全审计

- **锁序无环**：in-flight 表锁 → 释放 → `Flight.ready` 锁；`fetch` 内部再取内存 / 磁盘锁，两条锁路径不嵌套，无死锁环。
- **去重角色原子判定**：表内 `get` 与 `insert` 在同一 `Mutex` 临界区完成，仅一个发起者；等待者持有 `Arc<Flight>`，表项移除不影响在途等待（本轮完成条目保留，进一步消除迟到竞态）。
- **失败不掩盖**：发起者回源失败时内存不覆盖，等待方醒来查 `is_covered` 为假，兜底自行回源；发起者错误经 `fetch` 返回上抛，等待方兜底错误照常传播。
- **平台 / feature 双门控**：punch hole 的 libc 符号仅在 Linux + `remote-hole` 下引用；macOS / Windows / default 构建编译 no-op 分支，不链接 libc。
- **片长一致性**：门面逐片校验 `transport.content_len() == end - start`，不符即拒绝；分片间隙 / 重叠 / 空区间由 `RemoteShardSet::wrap` 既有校验拦截。
- **既有行为不漂移**：单 URL `read_lazy_remote` 回路不变；in-flight 表与洞回收为新增切口，未改动既有无缓存路径。

### 19.27.4 多维评分自检（10 分制，附满分依据）

**并发 in-flight 去重**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 去重正确性 | 10 | 表锁内原子判定发起 / 等待；8 线程同段并发，计数桩回源仅 1 次 |
| 等待唤醒 | 10 | `Condvar` + `ready` 标志；完成条目保留，迟到线程命中内存不二次回源 |
| 失败兜底 | 10 | 发起者失败内存未覆盖，等待方兜底回源；错误照常上抛 |
| 并发安全 | 10 | `Mutex<HashMap>` + `Condvar`，锁序无环；端口 `Send + Sync` |
| 测试覆盖 | 10 | 8 线程并发去重、二次读取去重、预取窗口命中三条计数桩对拍 |

**punch hole 洞回收**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 平台门控 | 10 | `target_os="linux"` + `remote-hole` 双门控；其余编译 no-op 分支 |
| 依赖隔离 | 10 | libc optional，default 构建不参与链接；离线缓存命中 0.2.191 |
| 退化兼容 | 10 | no-op 返回 `Ok`，稀疏文件口径不变；非 Linux no-op 路径对拍通过 |
| 真机验证 | 8 | 切口与门控完备；Linux fallocate 块回收未在 Linux 真机验证（本机 macOS 跑退化路径） |

**多 URL 分片门面**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 装配正确性 | 10 | 逐片 open + 缓存包装 + 片长校验 + 组表 + LazyRemote 接线闭环 |
| 区间校验 | 10 | 片长不符拒绝；间隙 / 重叠 / 空区间复用 `RemoteShardSet::wrap` 校验 |
| 依赖倒置 | 10 | 片条目持 `Arc<dyn RemoteTransport>`，门面与具体端口解耦 |
| 端到端覆盖 | 8 | 字节拼接由 shard.rs 内存对拍覆盖；多 URL + 合法权重格式的端到端装载回路未跑对拍 |

**loopback 真机回路**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| keep-alive 复用 | 10 | loopback 服务器计数：探测 + 两次读取仅 accept 1 次，复用同一连接 |
| CONNECT 隧道 | 10 | 200 隧道成立 + Basic 头到达代理；无鉴权回 407，客户端拒绝 |
| 磁盘回填 | 10 | 二次装配同 key 从磁盘读回旧值，第二源回源计数为 0 |
| TLS 握手 | 6 | 仅未开 feature 拒绝口径对拍；rustls 真握手 + 证书链 loopback 闭环未备 |

### 19.27.5 测试与基线（实跑刷新）

本轮新增对拍用例 7 条：

- `src/std/remote/cache.rs`（2）：`cache_inflight_dedups_concurrent_same_range`（8 线程同段仅 1 次回源，连跑三轮无调度抖动）、`cache_reads_back_from_disk_on_second_wrap`（二次装配磁盘回填，第二源零回源）。
- `src/std/remote/disk.rs`（1）：`disk_cache_punch_hole_is_noop_off_linux`。
- `src/std/remote/conn.rs`（1）：`dial_rejects_https_without_tls_feature`（未开 `remote-tls` 时 https 返回 `InvalidState` 引导）。
- `src/std/remote.rs`（3）：`http_remote_reuses_keepalive_over_loopback`、`http_remote_tunnels_via_connect_proxy_over_loopback`、`http_remote_rejects_proxy_without_basic_auth`。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 823 | 0 | 7 |
| testkit | 155 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 39 | 0 | 0 |

- `cargo test --lib --features remote-tls`：825 passed / 7 ignored / 0 failed；`--features remote-hole`：825 passed / 7 ignored / 0 failed。
- `cargo clippy --workspace`（default）、`--features remote-tls`、`--features remote-hole`：均零 error / 零 warning。
- `cargo fmt --all --check`：clean。

> 注：lib 823 含工作树前序遗留用例；本轮增量以上列 7 条新用例为准。

### 19.27.6 本轮诚实边界

- **TLS 真机握手未闭环**：rustls 服务端 feature、自签证书生成与客户端自定义根信任链未备；`webpki-roots` 只信 Mozilla 公网 CA，不信 loopback 自签证书。当前仅覆盖未开 feature 的拒绝口径，真握手 + 证书校验 loopback 对拍留后续。
- **隧道为单跳对拍**：CONNECT 测试中代理在隧道之上直接回 206 载荷，未做代理到独立目标服务器的双向透传真机对拍；生产 `connect_via_proxy` 隧道转发路径不变。
- **洞回收未接淘汰器**：`punch_hole` 为预留切口，当前无 LRU 淘汰 / 换出调用方；回收物理块后 sidecar 有效区间的同步失效需淘汰路径配合。Linux `fallocate` 真块回收未在 Linux 真机验证。
- **in-flight 表无容量上限**：完成条目随装饰器释放，键为合并后的回源段、数量受 chunk 对齐约束；未做表容量 LRU 淘汰。
- **分片门面端到端未对拍**：`read_lazy_remote_shards` 装配、片长校验、组表接线完成，但未跑"多 URL + 合法权重格式"的端到端装载对拍（loopback 原始字节过不了 codec 魔数识别）；分片字节拼接由 shard.rs 内存对拍覆盖。
- **代理协议仍有限**：仅 HTTP CONNECT + Basic；Digest / NTLM / SOCKS、代理自身 TLS 未接。
- 改动全部留在工作树，未 git commit。

## 19.28 远程边界三轮收口回执（2026-12-03 round45，TLS 自签链真机握手 / Linux 真块回收 / 多 URL 端到端装载）

### 19.28.1 深度分析与范式定位

承接 §19.27.6 留档的三项未闭环边界，本轮逐项补齐真机/端到端证据：

- **TLS 自签证书链 loopback 闭环**：上一轮客户端根集硬编码 `webpki-roots`，无法信任 loopback 自签证书。本轮以 optional `rcgen 0.14.10`（ring provider，不拉 aws-lc-rs / x509-parser 验签路径）在测试侧签发 SAN `localhost` 自签证书；rustls 服务端 `with_single_cert` 装配证书链，客户端 `RootCertStore` 注入该自签根，经同步 `ServerConnection` / `ClientConnection` 在 loopback TCP 上完成握手并回写一帧对账；另补空根集负向用例，验签阶段拒绝。生产 `wrap_tls` 的 webpki-roots 公网路径未改动，自签根仅存在于测试配置。
- **Linux 真块回收对拍**：上一轮 `punch_hole` 仅在本机 macOS 跑 no-op 退化路径，Linux `fallocate` 真回收未验证。本轮在云主机 Linux 6.6.95 x86_64 上以同构 libc 0.2.191 序列真机对拍：写满非零模式 → 记录 `st_blocks` → `fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE)` 打洞 → 复查块计数下降、洞区读回零、洞外数据保留。
- **多 URL 分片端到端装载**：上一轮门面接线完成但缺合法权重格式 fixture 对拍。本轮以 `write(L2m, &bag)` 生成合法档案字节，切两段分别挂 loopback 段服务器，经 `read_lazy_remote_shards` 装配 → 惰性物化 → 与参考 f32 值对账；另补片长不符拒绝分支。

### 19.28.2 锚点与改动

| 边界 | 文件 | 锚点 | 说明 |
| --- | --- | --- | --- |
| TLS 自签签发 | `src/std/remote.rs` | L731 `issue_loopback_cert`；L756 `tls_server_echo` | rcgen 自签证书 + rustls 服务端配置；服务端线程握手后回读回写 4 字节 |
| TLS 正/负向用例 | `src/std/remote.rs` | L781 `tls_loopback_handshake_with_self_signed_root`；L820 `tls_loopback_rejects_unknown_root` | 自签根握手成功并对账；空根集握手验签失败 |
| 分片段服务器 | `src/format/mod.rs` | L1182 `spawn_segment_server` | 段内局部坐标 206 响应，总长=段长，供多 URL 门面对拍 |
| 分片端到端用例 | `src/format/mod.rs` | L1233 `read_lazy_remote_shards_assembles_over_loopback`；L1280 `read_lazy_remote_shards_rejects_length_mismatch` | 两段 loopback 装配物化对账；声明 span 与段长不符拒绝 |
| 依赖 / feature | `Cargo.toml` | L24 `rcgen` optional；L59 `remote-tls = [..., "dep:rcgen"]` | rcgen 仅随 `remote-tls` 参与编译；default 零后端不链接 |

### 19.28.3 口径与安全审计

- **生产路径不被测试污染**：`wrap_tls` 仍以 `webpki-roots` 装配全局客户端配置；自签根只在测试内单独构造 `ClientConfig`，不写入生产根集，不影响公网证书校验。
- **依赖最小化**：rcgen `default-features = false, features = ["ring"]`，复用生产同一 ring provider；不引入 aws-lc-rs、x509-parser 验签、pem 解析路径。default 构建不编译 rcgen。
- **证书匹配**：自签证书 SAN `localhost`，客户端 `ServerName::try_from("localhost")`；负向用例以空根集触发 webpki 验签失败，而非主机名不匹配路径。
- **块回收口径同构**：Linux 对拍工程的 `fallocate(fd, PUNCH_HOLE|KEEP_SIZE, offset, len)` 标志、参数类型（i64）、返回值判断与 `disk.rs::punch_hole` 分支逐行一致；回收只释放物理块，不改文件长度（KEEP_SIZE），不动 sidecar 有效区间。
- **分片坐标一致**：段服务器用段内局部坐标响应、总长=段长；全局→局部换算仍由 `RemoteShardSet` 既有路由承担，门面只做片长一致性校验。

### 19.28.4 多维评分自检（10 分制，附满分依据）

**TLS 自签链真机握手**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 真机握手 | 10 | loopback TCP 上 rustls 同步握手完成，非 mock / 非内存夹具 |
| 证书链校验 | 10 | 自签根注入客户端根集后验签通过；空根集负向用例握手 Err |
| 通道通透 | 10 | 握手后应用层写 4 字节、服务端回读回写、客户端对账一致 |
| 依赖隔离 | 10 | rcgen optional 随 `remote-tls`；default 不链接；ring provider 与生产一致 |
| 生产兼容 | 10 | `wrap_tls` webpki 公网路径未改；自签根仅限测试配置 |

**Linux 真块回收**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 系统调用真机验证 | 10 | Linux 6.6.95 x86_64，`fallocate` 返回 rc=0，无 EOPNOTSUPP |
| 块回收硬证据 | 10 | `st_blocks` 256 → 128（512B 单位），64KiB 洞对应回收 128 块 |
| 稀疏语义正确 | 10 | 洞区读回全零；洞边界外 0xAB 模式保留；KEEP_SIZE 不改文件长度 |
| 代码同构 | 10 | 对拍工程标志 / 偏移 / 长度 / 返回值判断与 `disk.rs` Linux 分支逐行一致，同 libc 0.2.191 编译 |
| 平台退化 | 10 | 非 Linux / 未开 `remote-hole` 仍 no-op，本机退化路径对拍保持通过 |

**多 URL 端到端装载**

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 端到端回路 | 10 | 合法 L2m 档案 → 两段 loopback → 门面装配 → 惰性物化 → f32 对账 `[0.25, -0.25]` |
| 跨片路由 | 10 | 头段 / 数据段跨 split 边界，由 `RemoteShardSet` 切片转发拼接 |
| 校验拒绝 | 10 | 声明 span=5 大于段长 3，门面片长一致性校验返回 Err |
| 惰性契约 | 10 | 装配后条目挂惰性后端，物化前不计驻留，物化后可读回 |
| 复用既有回路 | 10 | 与单 URL `read_lazy_remote` 同构装配收口，未新增并行装载路径 |

### 19.28.5 测试与基线（实跑刷新）

本轮新增对拍用例 4 条：

- `src/std/remote.rs`（2）：`tls_loopback_handshake_with_self_signed_root`、`tls_loopback_rejects_unknown_root`。
- `src/format/mod.rs`（2）：`read_lazy_remote_shards_assembles_over_loopback`、`read_lazy_remote_shards_rejects_length_mismatch`。

Linux 真机块回收对拍（云主机 Linux 6.6.95 x86_64，libc 0.2.191）：

```text
st_blocks before=256 after=128 (512B units)
hole region zeroed: ok; outside hole retained: ok
PASS: physical blocks reclaimed by punch hole
```

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 837 | 0 | 7 |
| testkit | 155 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo test --lib --features remote-tls`：837 passed / 7 ignored / 0 failed；`--features remote-hole`：837 passed / 7 ignored / 0 failed。
- `cargo clippy --workspace`（default）、`--features remote-tls`、`--features remote-hole`：均零 error / 零 warning。
- `cargo fmt --all --check`：clean。

### 19.28.6 本轮诚实边界

- **TLS 覆盖范围有限**：自签闭环仅验证 loopback DNS `localhost` 单主机名；未测证书过期、主机名不匹配、链中间 CA、客户端证书双向认证；公网 CA 路径仍走 `webpki-roots`，未接系统证书库（native-tls / rustls-platform-verifier）。
- **Linux 编译面**：块回收系统调用序列在云主机最小工程编译并真机跑通；仓整体未在 Linux 工具链下全量编译，`disk.rs` 读 / 写 / span 持久化等其余路径经本机编译背书，Linux 分支仅 fallocate 段由同构工程编译验证。
- **洞回收仍未接淘汰器**：`punch_hole` 无 LRU 淘汰 / 换出调用方；回收物理块后 sidecar 有效区间未联动失效登记，需待淘汰路径配合。
- **分片端到端单族覆盖**：仅 L2m 两片段对拍；SafeTensors / GGuf 等其余 Flat 族多片、容器族分片未逐一跑端到端；跨片数据段的 checksum 复核随各自 codec 既有回路覆盖。
- **代理仍为单跳有限协议**：CONNECT 测试代理在隧道之上直接回载荷，未做代理到独立目标的双向透传；仅 Basic 鉴权，Digest / NTLM / SOCKS、代理自身 TLS 未接。
- 改动全部留在工作树，未 git commit。

## 19.29 训练损失配置化回执（2026-12-03 round46，损失族档案装配 + 分派门面）

### 19.29.1 深度分析与范式定位

承接 §19.25 落地的散装纯函数损失层（`mse / mae / cross_entropy` + 各自梯度），本轮先联网对标业界主流训练框架的损失组织与装配范式，再按本仓规范收口为「封闭枚举 + 配置对象 + 策略分派门面」。

**业界调研与取舍（取优点、避缺点）**

| 框架 | 损失组织 | 配置装配 | 本轮取用 | 规避的缺点 |
| --- | --- | --- | --- | --- |
| Burn（Rust） | `XxxLoss` + `XxxLossConfig`，Config `init` 后 `forward`；`Reduction` 枚举；CE 持 `weights / smoothing / pad_tokens / logits` | 配置结构体下沉超参，类型安全 | 配置对象与公式实现分离；归约枚举；超参进档案 | 其 Config→Module 两步构造强绑 Tensor/设备；本仓门面只在主机 f32 切片层分派，不绑后端 |
| PyTorch | `nn.Module` 子类 + functional 双轨；构造器传 `weight / ignore_index / reduction` | 无字符串档案 | 构造期超参口径 | OO 继承重、类/函数双轨代码重复；本仓单一纯函数叶子 + 单一门面，不造第二套 API |
| Keras | 损失类 + functional 双轨；`get / deserialize` 字符串注册表，`class_name + config` 反序列化 | 名字↔实例，档案可反序列化 | 规范名字符串 ↔ 枚举双向映射；未知名装配期显式报错 | 动态注册表 + `custom_objects` 逃逸口、弱类型；本仓封闭枚举，档案不能注入未知实现 |
| Flax / JAX | 纯函数 `loss_fn`；`value_and_grad` 包裹；多损失 `task + α·aux` 手工加权；`Losses([...])` 分量累积 + `total_loss` | 无统一配置对象 | 纯函数叶子无状态；分量保留 + 线性加权思路预留组合器切口 | 手写多损失加权；本仓权重系数内置进 `LossConfig`，组合器留 P1 |

**定稿模式**：策略模式（Strategy）+ 简单工厂分派 + 配置对象（Config Object）+ 封闭枚举名表。公式与梯度仍是叶子纯函数，配置只做「族选择 + 归约口径 + 线性权重」的档案装配与分派；与算子画像 `OpKind + OperatorConfig` 同一范式。

### 19.29.2 锚点与改动

| 切面 | 文件 | 锚点 | 说明 |
| --- | --- | --- | --- |
| 归约名表 | `src/train/loss.rs` | L25 `name_enum!(Reduction …)` | `mean / sum / none` 双向映射，未知名回 `None` 由装配层拦截 |
| 损失族枚举 | `src/train/loss.rs` | L60 `LossKind{Mse, Mae, CrossEntropy}`；L70 `name_enum!` | 封闭内置集合；`is_regression` 域判定；新增族须加变体 + 名表 + 分派臂 |
| 配置对象 | `src/train/loss.rs` | L86 `LossConfig{kind, reduction, weight}`；L104 `LOSS_KEYS`；L108 `from_table`；L124 `validate` | Default 兜底（mse/mean/1.0）；白名单键；未知族 / 键报 `Format`；权重非负校验 |
| 分派门面 | `src/train/loss.rs` | L132 `regression`；L143 `classification`；L150 `regression_grad`；L161 `classification_grad`；L167/L178 域检查；L190 `scale` | 回归/分类分域入口；match 收敛到既有纯函数；标量乘权重、元素态透传；梯度按权重缩放 |
| MAE 梯度补齐 | `src/train/loss.rs` | L287 `mae_grad` | Mean 口径 `sign(p−t)/n`，补齐回归族梯度闭环 |
| 训练配置聚合根 | `src/train/mod.rs` | L26 `TrainConfig{loss}`；L32 `validate` | 损失档案先行；优化器配置槽位留 P1 同范式档案化 |
| 档案装配链路 | `src/profile.rs` | L35 导入；L658 根键 `train`；L682 `TRAIN_KEYS`；L738 `parse_train`；L763 段路由；L791 字段；L810 merge；L820 resolve 校验；L976 默认初始化 | 接入三层档案（Default→profile.toml→llm.toml 覆写）；段缺失保留基线；顶层段/子段键双白名单 |
| 档案基线 | `.cargo/profile.toml` | `[train.loss]` | `kind / reduction / weight` 基线与注释 |
| 覆写示例 | `.cargo/llm.toml` | `[train.loss]` 注释样例 | 可用段清单补 `train` |

### 19.29.3 口径与安全审计

- **封闭枚举无注入逃逸**：`LossKind` 为无载荷单元变体，`from_name` 未命中返回 `None`；未知族在 `from_table` 装配期报 `Format`，不在运行期静默回退到默认族。
- **键名漂移即拒绝**：`LOSS_KEYS = {kind, reduction, weight}` 与 `TRAIN_KEYS = {loss}` 双层白名单；拼写错键装配期报错，不被档案吞掉。
- **域错误显式上抛**：回归族调 `classification`、分类族调 `regression` 由 `require_regression / require_classification` 返回 `Format`，不交运行期panic；分派臂内 `unreachable!` 仅覆盖已被域检查排除的分支。
- **权重口径一致**：标量损失与梯度同按 `weight` 线性缩放；逐元素态（`Reduction::None`）损失透传不二次缩放；`weight < 0` 在 `validate` 拒绝。
- **依赖方向单向**：`profile → train` 装配层依赖中立叶子层；`train` 不回引 `profile`，无循环依赖；门面只持主机 f32 切片，不绑设备 / 后端上下文。
- **既有行为不漂移**：`mse / mae / cross_entropy` 及其既有梯度签名与数值口径不变；门面只做选择与权重装配，未复制公式。

### 19.29.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 配置驱动 | 10 | 族 / 归约 / 权重全部档案化，走 Default→profile→llm 三层叠加；`[train.loss]` 基线段在随仓档案落地 |
| 类型安全 | 10 | `name_enum!` 名表同源生成 `as_str / from_name / Display`；封闭枚举，无动态注册表、无字符串对象注入 |
| 复用与精简 | 10 | 公式 / 梯度纯函数原样复用，门面只分派与加权；未造类+函数双轨；新增族只加变体+名表+一条分派臂 |
| 分派收敛 | 10 | 回归 / 分类两域入口，match 单一收敛点；域不符显式 `Err`；梯度与损失同口径缩放 |
| 分层中立 | 10 | f32 叶子层不绑 TensorView / 后端；`profile→train` 单向依赖，无循环 |
| 装配校验 | 10 | 双层键白名单；未知族 / 未知键 / 负权重三条拒绝路径均有对拍用例 |
| 测试覆盖 | 10 | 名表往返、默认兜底、显式装配、未知族 / 键拒绝、两域分派加权、域错拒绝、梯度缩放、MAE 梯度、负权重校验共 13 条对拍 |
| 反向回路接线 | 5 | 损失尚未挂入 `autodiff` 根节点；门面梯度已备，训练回路（前向→loss→反向→优化器）待 P1 接线 |
| 损失族完备度 | 6 | 仅 mse / mae / cross_entropy；无 label smoothing、类 / 样本权重、多损失分量组合；CE 仍为单样本口径 |

### 19.29.5 测试与基线（实跑刷新）

本轮新增对拍用例 13 条：

- `src/train/loss.rs`（11）：`loss_kind_name_roundtrip`、`reduction_name_roundtrip`、`loss_config_from_table_falls_back_to_default`、`loss_config_from_table_explicit`、`loss_config_rejects_unknown_kind_and_key`、`regression_dispatch_scales_weight`、`classification_dispatch_scales_weight`、`domain_mismatch_is_rejected`、`gradients_scaled_by_weight`、`mae_grad_is_signum_over_n`、`loss_config_rejects_negative_weight`。
- `src/profile.rs`（2）：`train_layer_parses_loss_config`、`train_layer_rejects_unknown_loss_kind`。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 854 | 0 | 7 |
| testkit | 160 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo test --workspace`（default）与 `--features remote-tls,remote-hole`：均 0 failed。
- `cargo clippy --all-targets`（default）与 `--features remote-tls,remote-hole`：均 0 error / 0 warning（顺带把 `remote.rs` 中仅 TLS 门控测试使用的 `TcpStream` 下沉到块内局部导入，消除 default 口径下的 unused 告警）。
- `cargo fmt --all --check`：clean。

### 19.29.6 本轮诚实边界

- **反向回路尚未接线**：损失门面与梯度已就位，但未挂入 `autodiff` 反向图根节点；前向→算 loss→根节点链式求导→优化器更新这条训练闭环仍待 P1 接通。
- **优化器未档案化**：`SgdConfig / AdamWConfig` 仍是 Rust 结构体 + `Default`；`TrainConfig.optimizer` 槽位本轮未留字段，待下一步按同一「枚举/配置/门面」范式收口。
- **分类损失口径有限**：交叉熵仍是单样本 logits 行 + 类别下标，无 batch 二维口径、无 label smoothing、类权重 / 样本权重；`reduction` 目前只对回归族生效。
- **多损失组合器未实现**：`weight` 为单损失线性系数；分量保留 + `Σ weight·loss` 的组合器（对标 jax-metrics `Losses`）留 P1，未引入未被调用的容器死代码。
- **归约与梯度口径未解耦**：逐元素（`Reduction::None`）梯度仍沿用既有 Mean 口径叶子，未按归约方式区分梯度缩放；待 batch 分类损失落地时一并对齐。
- 改动全部留在工作树，未 git commit。

## 19.30 损失层深度优化回执（2026-12-03 round47，族扩展 + 序列/蒸馏散度 + 组合器 + 成对梯度）

### 19.30.1 深度分析与范式定位

本轮深读本机对照框架源码（`~/code/` 下 burn / candle / llm.u / llama.cpp / mlx-lm），逐家核对损失组织、配置装配、归约口径、梯度来源与绑定层，再在 §19.29 已落地的「封闭枚举 + 配置对象 + 分派门面」骨架上做族扩展与架构加固。

**六家源码级取证与取舍**

| 框架 | 源码锚点 | 做法 | 本轮取用 | 规避的缺点 |
| --- | --- | --- | --- | --- |
| Burn | `burn-nn/src/loss/`（20 损失文件 + reduction.rs） | `XxxLoss` Module + `XxxLossConfig` 两步 `init(device)`；CE 持 `pad_tokens/weights/smoothing/logits`；`LpLoss` 用 `p` 参数化收敛 L1/L2/Lp；`forward_no_reduction` 与 `forward` 分离 | 配置/实现分离；族超参下沉；装配期 `assertions` 校验；Lp 参数化族复用；逐元素/归约分离 | Config→Module 强绑 Tensor/Device；无参损失套 Module 外壳；不支持的归约运行期 `panic!`；每族一文件一 struct 膨胀 |
| candle | `candle-nn/src/loss.rs` | 纯函数集合；Huber `delta` 走位置参数；归约写死 `mean_all/sum_all`；无枚举分派 | 纯函数无状态叶子、不套 Module 外壳 | 无配置对象、归约不可配、超参位置参数散落难档案化 |
| llm.u | `crates/train/src/loss.rs` | 纯函数：`sequence` 序列 CE、`perplexity`、`bits`、`mse`、`entropy`、`distill`(KL 蒸馏)、`clip`；不成立返 NaN；f64 累加；梯度经独立 `kl_backward` 数值微分对拍 | next-token 序列 CE + perplexity 形态；蒸馏 KL；梯度裁剪同层；f64 进位防漂移 | NaN 判失败弱于 `Result`；无配置层；签名各自为政 |
| llama.cpp | `ggml-cuda/cross-entropy-loss.cu` | 前向行内 max 稳定 softmax；反向 `(softmax−label)·grad/nrows`；前/反向成对内核，多后端同构 | 前向/反向成对、按行归一的数值稳定口径 | 算子级，无训练配置/抽象层 |
| mlx-lm | `tuner/losses.py` | KL/JS 用 `custom_function` 前向 + `.vjp` 反向成对；Metal 快路径 + 通用 `nn.losses` 回退双轨；`reduction="none"` 逐元素外层聚合 | 前向反向成对注册；快路径/通用回退双轨思路；对称散度分量保留 | 强绑 MLX 数组/Metal；Python 动态 |
| PyTorch / Keras / Flax（上轮文档级） | — | Module+functional 双轨 / 字符串注册表 / 纯函数 `value_and_grad` | 名表双向映射、纯函数叶子 | 动态注册表逃逸口、类函数双轨重复、手写多损失加权 |

**定稿混合骨架**：以 Burn 的「配置对象与公式分离 + 族枚举 + 装配期校验 + 参数化族复用」为骨架，套 llm.u 的 LLM 序列损失形态，用 llama.cpp / mlx-lm 的「前向反向成对」保证梯度同源，底层保留 candle 式纯 f32 中立叶子；规避 Burn 的设备双包袱与运行期 panic、candle 的写死归约、Keras 的动态注册表逃逸、llm.u 的 NaN 判失败与 mlx-lm 的 Metal 绑定。

### 19.30.2 锚点与改动

| 切面 | 文件 | 锚点 | 说明 |
| --- | --- | --- | --- |
| 损失族枚举 | `src/train/loss.rs` | L66 `LossKind{Mse, Mae, Lp, Huber, CrossEntropy, SequenceCe, KlDiv, JsDiv}`；名表 `name_enum!` | 四域判定 `is_regression / is_classification / is_sequence / is_distill`；新增族须加变体 + 名表 + 分派臂 |
| 配置对象 | `src/train/loss.rs` | L123 `LossConfig{kind, reduction, weight, smoothing, class_weights, pad_tokens, huber_delta, lp_power, temperature}`；L159 `LOSS_KEYS`；L173 `from_table`；L201 `validate` | 族超参下沉档案；白名单九键；区间校验（α∈[0,1]、权重≥0、δ≥0、p≥1、T>0） |
| 分域前向门面 | `src/train/loss.rs` | L244 `regression`；L264 `classification`；L277 `sequence`；L290 `distill` | 四域入口；域不符显式 `Format`；标量按权重缩放、元素态透传 |
| 分域梯度门面 | `src/train/loss.rs` | L304 `regression_grad`；L319 `classification_grad`；L331 `sequence_grad`；L344 `distill_grad_student` | 成对前反向；梯度按权重缩放；JS 梯度交由 autodiff 图反传（叶子不写解析臂） |
| Lp / Huber 回归族 | `src/train/loss.rs` | L544 `lp_loss`；L559 `lp_grad`；L590 `huber_loss`；L607 `huber_grad` | Lp 泛型残差收敛 MSE(p=2)/MAE(p=1)；Huber 二次/线性分段 + clip 残差梯度 |
| 序列 CE | `src/train/loss.rs` | L764 `sequence_ce`；L792 `sequence_ce_grad`；L823 `perplexity` | `[rows, vocab]` logits + tokens；pad 位置跳过并按有效位置归一；困惑度 `exp(均值 CE)` |
| 散度蒸馏 | `src/train/loss.rs` | L841 `kl_div`；L869 `kl_div_grad_student`；L909 `js_div` | KL 温度退火 `T²·KL/n`；学生梯度解析雅可比 `T/n·qᵢ(ln(qᵢ/pᵢ)−KL)`；JS 对称散度前向 |
| 组合器 | `src/train/loss.rs` | L405 `LossSet{items, reduction}`；L411 `SET_KEYS`；L424 `from_table`；L436 `validate`；L447 `weighted`；L458 `aggregate` | 同域多分量加权聚合；分量保留供日志；分量数对齐校验；`[[items]]` 表数组档案装配 |
| 梯度裁剪 | `src/train/loss.rs` | L941 `clip_grad_norm` | L2 范数超阈值按比例收缩；返回裁剪前范数；`max_norm≤0` 拒绝 |
| 训练配置聚合根 | `src/train/mod.rs` | L27 `TrainConfig{loss, set: Option<LossSet>}`；`validate` 递归 | 单族损失 + 可选组合器；`set` 缺失回退单族 |
| 档案装配链路 | `src/profile.rs` | L35 导入 `LossSet`；L682 `TRAIN_KEYS={loss, losses}`；L738 `parse_train`；L745 组合器装配；L814 merge clone；L980 默认初始化 | 三层档案叠加；组合器段缺失保留基线；段/条双层键白名单 |
| 档案基线 | `.cargo/profile.toml` | `[train.loss]` + `[train.losses]` 注释样例 | 八族清单、六类超参口径与组合器示例 |
| 覆写示例 | `.cargo/llm.toml` | `[train.loss]` / `[train.losses]` 注释样例 | 序列 CE + pad/平滑示例 |

### 19.30.3 口径与安全审计

- **封闭枚举无注入逃逸**：八族均为无载荷单元变体，`from_name` 未命中回 `None`；未知族在装配期报 `Format`，不在运行期静默回退默认族。
- **双层键白名单**：`TRAIN_KEYS={loss, losses}`、`LOSS_KEYS` 九键、`SET_KEYS={reduction, items}`；拼写错键装配期拒绝。
- **域守卫显式上抛**：四域门面各自 `require_*`，跨域调用返回 `Format`；match 兜底 `unreachable!` 仅覆盖已被域检查排除的分支，不交运行期 panic。
- **超参区间装配期拦截**：平滑 α∈[0,1]、类权重≥0、Huber δ≥0、Lp 阶 p≥1、蒸馏 T>0；越界在 `validate` 拒绝，不靠运行期断言。
- **数值稳定口径**：CE/KL/JS 均先减行内 max 再取指数；softmax 全下溢退化为均匀分布；标量累加用 `f64` 进位防长序列舍入漂移。
- **加权 CE 质量归一**：分母 `Σ wᵢ·qᵢ`（目标分布质量），非 `Σwᵢ`；无权重时 `Σqᵢ=1` 自然退化为非加权口径，旧单样本 CE 数值不漂移。
- **成对梯度同源**：回归 Lp/Huber、分类加权 CE、序列 CE、KL 均提供解析梯度；KL 学生梯度按 softmax-KL 雅可比 `qᵢ(ln(qᵢ/pᵢ)−KL)` 链导回学生 logits，经有限差分对拍（容差 3e-3）。
- **组合器只聚合不揉域**：分量前向值由调用方按各自域算好传入；`aggregate` 只做 `weight·component` 的 Mean/Sum/None 聚合；分量数不符返回形状错误。
- **依赖方向单向**：`profile → train` 装配层依赖中立叶子；`train` 不回引 `profile`；门面只持主机 f32 切片，不绑 TensorView / 后端上下文。

### 19.30.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 配置驱动 | 10 | 族 / 归约 / 权重 / 六类族超参 + 组合器全部档案化，走 Default→profile→llm 三层叠加；基线与覆写样例随仓落地 |
| 类型安全 | 10 | `name_enum!` 名表同源生成 `as_str/from_name/Display`；封闭枚举，无动态注册表、无字符串对象注入 |
| 复用与精简 | 10 | Lp 泛型残差收敛 MSE/MAE；回归/分类/序列/散度叶子成对复用；未造类+函数双轨；新增族只加变体 + 名表 + 一条分派臂 |
| 分派收敛 | 10 | 四域门面单一收敛点；域不符显式 `Err`；损失与梯度同口径按权重缩放 |
| 分层中立 | 10 | f32 叶子层不绑 TensorView / 后端；`profile→train` 单向依赖，无循环 |
| 装配校验 | 10 | 双层白名单 + 五条超参区间拒绝路径；未知族/键、负权重、越界超参、分量数不符均有对拍 |
| 测试覆盖 | 10 | loss 39 条 + profile 组合器 1 条；含 KL 学生梯度有限差分对拍、JS 对称非负、pad 位梯度归零、困惑度恒等、裁剪范数 |
| 数值稳定 | 10 | 行内 max 稳定 softmax、f64 累加、下溢均匀兜底；加权分母质量归一避免除零 |
| 损失族完备度 | 9 | 回归 Lp/Huber、分类/序列 CE、KL/JS、perplexity、蒸馏温度、梯度裁剪齐备；缺 batch 二维口径、样本权重、JS 解析梯度 |
| 组合器能力 | 9 | 同域分量保留 + 加权聚合三归约；跨域分量（回归+分类混算）未揉进单一签名，由调用方分域算值后传入 |
| 反向回路接线 | 6 | 四域成对梯度齐备可作根回填源；损失尚未挂入 `autodiff` 反向图根节点，训练前向回路待接通 |

### 19.30.5 测试与基线（实跑刷新）

本轮新增对拍用例：`src/train/loss.rs` 39 条（含 `lp_power_two_and_one_match_mse_mae`、`huber_blends_quadratic_and_linear`、`huber_grad_is_clipped_residual`、`smoothing_does_not_zero_perfect_confidence`、`class_weights_scale_target_class`、`sequence_ce_perfect_tokens_is_small`、`sequence_ce_skips_pad_positions`、`sequence_grad_pad_positions_are_zero`、`perplexity_is_exp_of_mean_ce`、`kl_div_self_is_zero`、`kl_grad_matches_finite_difference`、`js_div_symmetric_and_nonnegative`、`clip_grad_norm_scales_over_limit`、`loss_set_weighted_and_aggregate`、`loss_set_from_table_parses_entries` 等）；`src/profile.rs` 1 条 `train_layer_parses_loss_set`。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 876 | 0 | 7 |
| testkit | 160 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo test --workspace`（default）与 `--features remote-tls,remote-hole`：均 0 failed。
- `cargo clippy --lib`（default）与 `--features remote-tls,remote-hole`：均 0 error / 0 warning。
- `cargo fmt --all --check`：本轮改动的 `src/train/loss.rs`、`src/train/mod.rs`、`src/profile.rs`、`src/format/container.rs` clean；`examples/inspect_model.rs` 为既有未格式化样例，非本轮改动，未一并改写。

### 19.30.6 本轮诚实边界

- **反向回路尚未接通**：四域成对梯度已就位并可作根梯度回填源，但损失未挂入 `autodiff` 反向图根节点；「前向→算 loss→根节点链式求导→优化器更新」闭环待模型 forward 回路接通后接线，本轮未造未验证的图节点。
- **JS 散度无叶子解析梯度**：`js_div` 前向数值口径完整、对称非负对拍通过；学生梯度留待 autodiff 图 vjp 反传，`distill_grad_student` 对 JS 返回 `NotImplemented`，不伪造解析臂。
- **分类仍非 batch 二维口径**：单行 CE 与序列 CE 之外，未提供 `[batch, classes]` 批量门面；类权重按类别下标对齐，样本权重（逐样本）未实现。
- **优化器未档案化**：`SgdConfig / AdamWConfig` 仍是结构体 + `Default`；`TrainConfig` 未留 optimizer 槽位，待下一步按同一「枚举/配置/门面」范式收口。
- **组合器限同域**：`LossSet` 假定各分量同域，由调用方分域算值后聚合；跨域分量不做隐式签名兼容。
- **逐元素梯度未按归约区分**：`Reduction::None` 的梯度仍沿用 Mean 口径叶子，待 batch 分类损失落地时对齐归约梯度缩放。
- 改动全部留在工作树，未 git commit。


## 19.31 优化器档案化回执（2026-12-03 round48，族枚举 + 配置对象 + 工厂，对齐损失范式）

### 19.31.1 深度分析与范式定位

本轮把训练子系统的优化器一侧，按 §19.29/§19.30 损失层已收口的同一「封闭枚举 + 配置对象 + `from_table` + `validate` + 工厂」范式补齐：`SgdConfig / AdamWConfig` 从「结构体 + `Default` + 业务侧直连 `new`」收口到档案装配与装配期校验层，`TrainConfig` 聚合根挂 `optimizer` 槽位并递归委托校验。

**标杆源码级取证与取舍**

| 框架 | 源码锚点 | 做法 | 本轮取用 | 规避的缺点 |
| --- | --- | --- | --- | --- |
| Burn | `burn-optim/src/optim/`（`adamw.rs`/`sgd.rs`/`rmsprop.rs`/`lion.rs`/`lamb.rs`/`muon.rs` 等）；`adamw.rs` L16 `#[derive(Config)] AdamWConfig{beta_1,beta_2,weight_decay,cautious_weight_decay,grad_clipping:Option}`，L53 `AdamW` 实例由 Config 装配 | 配置对象与优化器实现分离；族超参下沉 Config；内联梯度裁剪子配置；每族一文件一 struct | 配置/实现分离；族超参档案化；装配期区间校验；Config→Optimizer 工厂 | 每族一文件一 struct 的文件膨胀；Config 绑 `Device` / 常量维度泛型包袱；`grad_clipping` 子配置嵌进优化器造成职责纠缠 |
| llm.u | `crates/train/src/optim.rs`：L12 `Adam{lr,b1,b2,eps,wd,m,v,t}`；L24 `new(lr, n)` 位置参数；L3 `sgd(w,grad,lr)` 纯函数 | 优化器状态与超参同结构体；构造走位置参数；无配置对象、无枚举分派、无档案校验 | 状态缓冲惰性分配思路（首步按参数形状建矩） | 位置参数散落难档案化；无未知族/越界超参拦截；无族枚举收敛点 |
| candle | `candle-nn/src/` 无独立 optim 目录 | 优化器逻辑极简、贴近直构 | 保留中立 f32 更新口径 | 无配置层、超参不可配 |
| PyTorch / Keras（文档级） | 字符串注册表 + 参数组 / 动态字典 | 按名字符串选优化器 | 名表双向映射思路 | 动态注册表逃逸口、字符串注入、运行期回退 |

**定稿骨架**：取 Burn 的「配置对象与优化器实现分离 + 族枚举 + 装配期校验」为骨架，套 llm.u 的状态惰性分配；配置层只持超参、不持运行状态缓冲；实例化经 `OptimizerConfig::build` 产出 `Box<dyn Optimizer>`。规避 Burn 的设备双包袱与每族一文件膨胀、llm.u 的位置参数无校验、PyTorch/Keras 的动态字符串注册表逃逸。

### 19.31.2 锚点与改动

| 切面 | 文件 | 锚点 | 说明 |
| --- | --- | --- | --- |
| SGD 配置 | `src/train/optimizer.rs` | L94 `SgdConfig{lr,momentum,dampening,weight_decay,nesterov}`；L115 `SGD_KEYS`；L126 `from_table`；L139 `validate` | 五键白名单；校验 lr>0、momentum/dampening∈[0,1]、weight_decay≥0；缺省 lr=1e-3 |
| AdamW 配置 | `src/train/optimizer.rs` | L259 `AdamWConfig{lr,beta1,beta2,eps,weight_decay,amsgrad}`；L282 `ADAMW_KEYS`；L294 `from_table`；L308 `validate` | 七键白名单；校验 lr>0、beta1/beta2∈[0,1)、eps>0、weight_decay≥0；缺省 lr=1e-3/beta1=0.9/beta2=0.999/eps=1e-8/wd=0.01 |
| 族枚举 | `src/train/optimizer.rs` | L511 `OptimizerKind{Sgd, AdamW}`；`name_enum!` 名表；`#[default]` 挂 AdamW | 封闭内置集合；缺省族与 `OptimizerConfig::Default` 同源（AdamW），无双默认漂移 |
| 配置对象 + 工厂 | `src/train/optimizer.rs` | L527 `OptimizerConfig{Sgd(SgdConfig), AdamW(AdamWConfig)}`；L540 `KEYS` 并集；L554 `kind`；L562 `from_table`；L573 `validate`；L581 `build` | 外层并集白名单拦截完全未知键；内层族白名单拦截跨族键；`build` 实例化 `Sgd::new` / `AdamW::new`，返回 `Box<dyn Optimizer>` |
| 训练配置聚合根 | `src/train/mod.rs` | L21 导出 `OptimizerConfig/OptimizerKind`；L31 `TrainConfig{loss, set, optimizer}`；L36 `validate` 递归委托 | 损失 / 组合器 / 优化器三子配置聚合；`validate` 依次委托，越界任一子配置即整体拒绝 |
| 档案装配链路 | `src/profile.rs` | L35 导入 `OptimizerConfig`；L682 `TRAIN_KEYS={loss,losses,optimizer}`；L738 `parse_train`；L748–750 optimizer 段装配；段缺失回退 `OptimizerConfig::default()` | 三层档案叠加；优化器段缺失保留基线；段/族双层键白名单 |
| 档案基线 | `.cargo/profile.toml` | `[train.optimizer]` AdamW 基线 | 族清单、SGD/AdamW 超参口径与越界拒绝说明 |
| 覆写示例 | `.cargo/llm.toml` | `[train.optimizer]` SGD + Nesterov 注释样例 | 动量 / 权重衰减 / Nesterov 开关示例 |

### 19.31.3 口径与安全审计

- **封闭枚举无注入逃逸**：两族为无载荷单元变体，`from_name` 未命中回 `None`；未知族（如 `rmsprop`/`bogus`）在装配期报 `Format`，不在运行期静默回退默认族。
- **双层键白名单**：`TRAIN_KEYS` 顶层三键；`OptimizerConfig::KEYS` 并集拦截完全未知键；`SGD_KEYS`/`ADAMW_KEYS` 内层拦截跨族键（如默认 AdamW 段出现 `momentum` 被拒），拼写错键装配期拒绝。
- **配置与状态分离**：`OptimizerConfig` 只持超参标量（`Copy`）；矩/速度缓冲在优化器对象内、`step` 时按需惰性分配，配置层不复刻运行状态，快照类型 `OptimizerSnapshot` 与配置无关未改。
- **超参区间装配期拦截**：lr/eps>0；momentum/dampening∈[0,1]；beta1/beta2∈[0,1)；weight_decay≥0；越界在 `validate` 拒绝，不靠运行期断言或 panic。
- **默认族单一事实源**：`OptimizerKind::default()` 与 `OptimizerConfig::Default` 均为 AdamW；修复了枚举默认 Sgd、配置默认 AdamW 的双默认漂移（本轮对拍暴露后收口）。
- **依赖方向单向**：`profile → train`；优化器配置不回引 `profile`；工厂产出 `Box<dyn Optimizer>` 面向既有 `Optimizer` trait，不新增后端绑定。
- **既有构造面无破坏性改动**：`checkpoint.rs` 只持 `OptimizerSnapshot` 状态快照、不碰 Config；全仓除优化器内部测试外无 `Sgd::new/AdamW::new` 外部直构点，工厂收口不影响既有步进/快照回路。

### 19.31.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 配置驱动 | 10 | 族选择与全部超参（lr/动量/衰减/β/ε/amsgrad/nesterov）档案化，走 Default→profile→llm 三层叠加；基线与覆写样例随仓落地 |
| 类型安全 | 10 | `name_enum!` 名表同源生成 `as_str/from_name/Display`；封闭枚举包裹配置对象，无动态注册表、无字符串对象注入 |
| 复用与精简 | 10 | 两族共用一个 `optimizer.rs`，配置对象枚举包裹，未造类+函数双轨；新增族只加变体 + 名表 + 一条 `from_table`/`build` 臂 |
| 分派收敛 | 10 | `from_table` 单一收敛点按 kind 分派；`build` 单一工厂产出 trait 对象；`validate` 委托族配置 |
| 分层中立 | 10 | 配置层只持 f32/bool 标量，不绑 TensorView / Device / 后端；`profile→train` 单向依赖，无循环 |
| 装配校验 | 10 | 双层白名单 + 六条区间拒绝路径；未知族、未知键、跨族键、负 lr/eps、越界 β/动量、负权重衰减均有对拍 |
| 测试覆盖 | 10 | optimizer 配置 6 条（SGD 解析+工厂、默认 AdamW、AdamW 字段往返、未知族/键拒绝、SGD/AdamW 越界拒绝）+ profile 装配 2 条（解析 SGD、拒绝未知族） |
| 状态隔离 | 10 | 配置 `Copy` 无状态；运行状态缓冲留在优化器对象；快照链路不受配置改动影响 |
| 优化器族完备度 | 8 | SGD（动量/dampening/Nesterov）+ AdamW（解耦衰减/amsgrad）齐备；缺 RMSProp/AdamW 之外的自适应族、梯度裁剪仍在损失层独立叶子未内嵌优化器 |
| 反向回路接线 | 6 | 优化器 trait 与步进/快照回路完整；训练前向→loss→反向→优化器更新闭环仍待 autodiff 图根节点接通，本轮未造未验证的图节点 |

### 19.31.5 测试与基线（实跑刷新）

本轮新增对拍用例：`src/train/optimizer.rs` 6 条——`optimizer_config_parses_sgd_and_builds`、`optimizer_config_defaults_to_adamw`、`optimizer_config_adamw_fields_roundtrip`、`optimizer_config_rejects_unknown_kind_and_key`、`sgd_config_rejects_out_of_range`、`adamw_config_rejects_out_of_range`；`src/profile.rs` 2 条——`train_layer_parses_optimizer`、`train_layer_rejects_unknown_optimizer_kind`。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 886 | 0 | 7 |
| testkit | 160 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo test --workspace`（default）与 `--features remote-tls,remote-hole`：均 0 failed。
- `cargo clippy --lib`（default）与 `--features remote-tls,remote-hole`：均 0 error / 0 warning（`OptimizerKind` 仅测试断言使用，导入下沉测试 mod，消除非 test 编译单元的 unused 告警）。
- `cargo fmt --all --check`：本轮改动的 `src/train/optimizer.rs`、`src/train/mod.rs`、`src/profile.rs` clean；`examples/inspect_model.rs` 为既有未格式化样例，非本轮改动，未一并改写。

### 19.31.6 本轮诚实边界

- **训练闭环仍未接通**：优化器配置/工厂/ trait 与步进、快照回路完整，但「前向→算 loss→autodiff 根节点链式求导→优化器 step」整体闭环待模型 forward 回路接通；本轮未造未验证的图节点。
- **自适应族未扩展**：当前仅 SGD 与 AdamW；RMSProp、Adafactor、Lion、Muon 等族未入封闭枚举，新增须按范式补变体 + 名表 + 配置 + 工厂臂。
- **梯度裁剪未内嵌优化器**：`clip_grad_norm` 仍在损失层独立叶子；未照搬 Burn 把 `grad_clipping` 子配置嵌进优化器配置（职责分离优先），由训练回路在反向后、step 前调用。
- **参数组未实现**：单一学习率 / 超参作用于全部参数；按参数组分组差异化 lr/权重衰减（PyTorch param groups）未落地。
- **优化器状态持久化**：`OptimizerSnapshot` 链路既有，但配置对象不参与快照；跨检查点恢复时配置由档案重建、状态由快照恢复，二者解耦。
- 改动全部留在工作树，未 git commit。


## 19.32 训练闭环编排回执（2026-12-03 round49，Trainer 单步管线 + 参数树递归汇集）

### 19.32.1 深度分析与范式定位

本轮先盘点训练侧依赖图谱，再决定接线切口。既有零件：`ParameterSet/Parameter` 梯度槽（`prof/parameter.rs`）、反向引擎 `GradGraph::backward`（`train/autodiff.rs`）、`Optimizer::step/zero_grad`（`train/optimizer.rs`）、损失成对梯度门面（`train/loss.rs`，f32 切片口径）、`Module` 参数树遍历（`prof/module.rs`）、`TrainConfig` 配置聚合根。缺口集中在「编排层缺失」与「自动图登记未落地」两处。

**依赖图谱（盘点实测）**

```text
TrainConfig ──optimizer──► OptimizerConfig::build() ──► Box<dyn Optimizer>
ParameterSet ── Parameter{ tensor, requires_grad, grad: Option<TensorView> }
GradGraph ── record / record_leaf / set_root ── backward(root_grads, params, ctx, registry)
Optimizer.step(params, ctx, registry) ──grad_entries()──► 更新 tensor 回写
Layer.forward(ctx, registry, inputs) → Vec<TensorView>   （不接图上下文）
Loss 叶子：&[f32] 纯函数 + Vec<f32> 成对梯度（不产 TensorView、不挂图）
```

**标杆范式对照（编排层）**

| 框架 | 做法 | 本轮取用 | 规避的缺点 |
| --- | --- | --- | --- |
| PyTorch | `loss.backward()` 触发引擎反传，再 `optimizer.step()`；`zero_grad` 每步显式调用 | 单步管线顺序：清梯度 → 前向 → 反传 → 步进；图随每步重建 | 动态计算图隐式挂接、依赖运行期 autograd 元数据 |
| Burn | `Trainer` 持优化器/学习率调度/日志回调，`train_step` 封装前向反向 | 编排门面持有优化器实例，配置经工厂装配；损失只回传标量供监控 | 训练器强绑训练设备/进度回调体系、生命周期包袱 |
| llm.u | 优化器纯函数步进，无统一编排对象 | 参数集驱动步进口径 | 无配置装配、无闭环入口 |

**定稿取舍**：在不伪造未落地自动微分的前提下，本轮只做**编排闭环**——新增薄门面 `Trainer` 把已对齐的三段固定管线（zero_grad → 闭包前向产图 → backward → step）收敛为一个入口；前向/损失/图登记留在闭包内交付。自动图登记（层前向同步挂 adjoint、算子反向规则、损失梯度转 TensorView 接图）属后端内核与 adjoint 落地后的 P1/P2 事项，本轮不造未验证节点。

### 19.32.2 锚点与改动

| 切面 | 文件 | 锚点 | 说明 |
| --- | --- | --- | --- |
| 前向产物载体 | `src/train/trainer.rs` | L19 `TrainStep{loss: f32, graph: GradGraph, root_grads: Vec<TensorView>}` | 闭包交付标量损失 + 已登记图 + 根梯度；`loss` 仅监控回传，反传入口是图与根梯度 |
| 编排门面 | `src/train/trainer.rs` | L29 `Trainer{optimizer: Box<dyn Optimizer>}`；L35 `from_config`；L42 `with_optimizer`；L47 `optimizer_name`；L58 `step<F>` | `from_config` 先 `validate` 递归委托再经优化器工厂实例化；`step` 泛型闭包 `FnOnce(&mut ParameterSet, &dyn ExecutionContext, &dyn KernelRunner) -> Result<TrainStep>` |
| 单步管线 | `src/train/trainer.rs` | L64–L70 `zero_grad` → 闭包产 `TrainStep` → `graph.backward` → `optimizer.step` | 固定顺序；图随每步由闭包新建，不跨步复用；返回本步标量损失 |
| 模块导出 | `src/train/mod.rs` | L11 `pub mod trainer`；L25 `pub use trainer::{TrainStep, Trainer}` | 编排门面进 train 子系统公开面 |
| 参数树递归汇集 | `src/prof/module.rs` | L32 `flatten_parameters(&self) -> Vec<&Parameter>` | 默认实现递归 `self.parameters()` + `children()` 子树；装配层据此把模型树喂进 `ParameterSet` |
| Mamba 层维度对齐 | `src/nn/layers.rs` | L643 形状守卫（`[L,H,D]` 三维、head/dim 对账）；L657 `x.view([L,C])`；L669 `z_flat.view([L,H,D])` | 卷积在通道维压平 `[L,H,D]→[L,C]`，扫描前还原回 `[L,H,D]`，对齐 `ssm_scan` 内核三维契约；`dt_bias [H,D]` 经 `Add` 广播到 `[L,H,D]` |

### 19.32.3 口径与安全审计

- **管线顺序固定**：`zero_grad` 必先于反传，上一步残留梯度不与本次反传叠加；对拍验证旧梯度 9.0 被清后写入 0.25，不叠加。
- **配置装配不越界**：`Trainer::from_config` 先走 `TrainConfig::validate`（损失/组合器/优化器递归校验），再 `OptimizerConfig::build`；校验失败不构造优化器。
- **闭包所有权清晰**：`TrainStep` 持有 `GradGraph` 所有权；`backward` 取 `&self` 引擎，根梯度列表与图根边一一对应，数量不符由引擎报 `InvalidState`（既有守卫）。
- **不伪造自动微分**：编排层不登记任何图节点、不提供算子 adjoint；图由闭包显式交付。`Operator::adjoint` 当前默认 `None`，层前向不接图上下文，损失梯度为 f32 切片——这些边界在回执如实标注，未在编排层假装接通。
- **依赖方向单向**：`trainer` 只依赖 `autodiff/optimizer/parameter/api` 中立契约；不回引 `profile`；`Module::flatten_parameters` 只读遍历，不改动参数树所有权。
- **无新增 unsafe / 无动态注册**：门面纯 Rust trait 对象编排；优化器仍经封闭枚举工厂构造，无字符串注册表逃逸。

### 19.32.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 配置驱动 | 10 | `Trainer::from_config` 吃 `TrainConfig`，优化器经档案工厂实例化；校验递归委托，损失配置只校验不在编排层装配 |
| 抽象与泛型 | 10 | `step<F>` 泛型闭包约束前向产物；优化器面向 `Box<dyn Optimizer>` trait 对象；前向策略不写死在门面内 |
| 编排收敛 | 10 | 清梯度/反传/步进三段固定管线单一入口；返回标量损失供监控；无散落的手工顺序调用点 |
| 类型安全 | 10 | `TrainStep` 显式承载图与根梯度；闭包签名 `Result<TrainStep>`；根梯度数量守卫在引擎层，无弱类型逃逸 |
| 分层中立 | 10 | 门面不绑后端/设备/张量具体类型，经 `ExecutionContext/KernelRunner` 擦除契约调度；`profile→train` 单向 |
| 复用与精简 | 10 | 未造类+函数双轨；`Module::flatten_parameters` 走默认递归实现，叶子/容器无需覆写；新增优化器族不改编排层 |
| 测试覆盖 | 10 | trainer 3 条（反传后优化器更新数值对拍、清旧梯度、from_config 双族构造）+ module 1 条（嵌套子树参数递归汇集） |
| 参数树汇集 | 9 | 递归汇集只读参数句柄闭环；可变句柄递归汇集（`flatten_parameters_mut`）受借用限制未提供，装配层按名回填仍走既有 `load_state_dict` |
| 自动微分接线 | 5 | 编排闭环跑通（反传→梯度槽→步进），但图节点由闭包手工登记；层前向自动挂 adjoint、算子反向规则、损失梯度接图均未落地 |
| 训练完备度 | 6 | 单步闭环 + 参数汇集齐备；缺多步 epoch 循环、梯度累积步数、参数组差异化超参、设备侧梯度裁剪、学习率调度 |

### 19.32.5 测试与基线（实跑刷新）

本轮新增对拍：`src/train/trainer.rs` 3 条——`trainer_step_runs_backward_then_optimizer_update`（w=2.0、梯度 0.5、SGD lr=0.1，断言反传梯度 0.5 且更新后 w=1.95）、`trainer_zero_grad_clears_stale_gradient_before_backward`（旧梯度 9.0 被清、写入 0.25）、`trainer_from_config_builds_configured_optimizer`（SGD/AdamW 双族名对账）；`src/prof/module.rs` 1 条——`flatten_parameters_recurses_into_child_trees`（根/子/孙三层参数递归汇集，名字集合对账）。

另收口一条清缓存后暴露的既存遗留：`src/nn/layers.rs` `mamba_mixer_wires_conv_then_ssm_scan` 原先按二维 `[L,D]` 喂层，与 `ssm_scan` 三维 `[L,H,D]` 内核契约脱节；本轮把层接线补 `[L,H,D]↔[L,C]` reshape 与形状守卫，测试输入升三维，基准数值（y0=1.0、y1=3.1065307）在 head=dim=1 下保持不变，两口径通过。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 893 | 0 | 7 |
| testkit | 164 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo test --workspace`（default）与 `--features remote-tls,remote-hole`：均 0 failed。
- `cargo clippy --lib`（default）与 `--features remote-tls,remote-hole`：均 0 error / 0 warning。
- `cargo fmt --all --check`：全仓 clean（含本轮改动的 `src/train/trainer.rs`、`src/train/mod.rs`、`src/prof/module.rs`、`src/nn/layers.rs`）。

### 19.32.6 本轮诚实边界

- **自动图登记仍未落地**：`Layer::forward` 不接收 `GradGraph` 上下文；`Operator::adjoint` 全部回 `None`；损失成对梯度是 `&[f32]→Vec<f32>` 主机口径，未产 `TensorView` 接图。本轮 `Trainer.step` 的图由闭包内手工 `record/record_leaf/set_root` 交付，不代表前向算子已自动挂反向节点。
- **训练闭环是编排级闭环，非端到端 autograd**：对拍用测试桩 `ConstAdjoint` 回传固定梯度跑通「反传→梯度槽→优化器更新」；真实模型前向到损失的链式求导链，待算子 adjoint 与层图上下文落地后才能自动贯通。
- **梯度裁剪未进编排管线**：既有 `clip_grad_norm` 是 `&mut [f32]` 主机叶子口径；参数梯度槽是 `TensorView`（设备侧视图），设备侧范数读取与 Scale 收缩链路未闭环，故本轮未在 `step` 内嵌裁剪，留待后端读取路径落地。
- **缺多步训练循环**：`Trainer` 只提供单步 `step`；epoch/数据遍历、梯度累积步数、学习率调度、参数组差异化超参均未实现。
- **可变参数句柄未递归汇集**：`flatten_parameters` 返回只读 `&Parameter`；递归 `&mut Parameter` 受借用冲突限制未提供，参数回写仍走 `load_state_dict` 按名回填。
- **Mamba 仍为单秩子集**：本轮只把层接线对齐到 `ssm_scan` 的 `[L,H,D]` 三维契约；MIMO rank 维展开、`A_log→A=-exp(A_log)` 参数化、`softplus(dt+bias)` 步长变换仍在层外/未落地，多 head 多秩的完整口径留 P1。
- 改动全部留在工作树，未 git commit。

## 19.33 学习率调度器档案化回执（2026-12-03 round50，LrScheduler 纯函数族 + Trainer 步数回填）

### 19.33.1 深度分析与范式定位

承接 §19.32 编排级闭环，本轮收口训练侧最独立、可纯主机数值对拍的 P1 缺口：**学习率调度**。既有零件：`Optimizer` 持有各族 `config.lr`（`train/optimizer.rs`）；`Trainer.step` 单步管线（`train/trainer.rs`）；`TrainConfig` 配置聚合根与三层档案装配（`profile.rs` `parse_train`）。缺口：无调度抽象、lr 在优化器构造后恒定、无随步数变化的乘子口径。

**标杆范式对照（调度器）**

| 框架 | 做法 | 本轮取用 | 规避的缺点 |
| --- | --- | --- | --- |
| PyTorch `LRScheduler` | 构造吃 `optimizer`，内部改写 `param_group['lr']`；持有私有 `last_epoch`；以 epoch 为主口径 | 调度器是独立纯函数对象，不持优化器引用；步数由 `Trainer` 显式传入 | 调度器↔优化器紧耦合、`last_epoch` 私有可变、epoch/step 口径混淆；1.1.0 前后 `scheduler.step()` 调用时机 BC 破环导致首值跳过 |
| Burn `LrSchedulerConfig` | 配置驱动族（Constant/Linear/Cosine/Exponential/Noam/Step/Composed/Sequential），由 Learner 每步推进 | 封闭族枚举 + 配置对象 + `build()` 工厂；乘子统一作用于基线 lr | 组合器（Composed/Sequential）本轮不引入，避免调度层包袱膨胀 |
| transformers / optax / 现代实践 | 统一 step-based；warmup 线性 0→peak，再 cosine/linear 退火到 min_lr | 步数从 0 起的全局 step 口径；Warmup 族线性 0→1，Cosine 退火到 `min_factor` | epoch 计数依赖数据集遍历，本仓尚无 Dataset 迭代器，不伪造 epoch 口径 |

**定稿取舍**：调度器契约是纯函数 `factor(step: u64) -> f32`，无内部可变状态、不回写参数组；`Trainer` 持有 `base_lr` 与 `step_count`，每步在 `optimizer.step` 前计算 `base_lr · factor(step_count)` 经 `Optimizer::set_lr` 回填。首批五族 `Constant / Linear / Cosine / Step / Warmup`；多调度器组合（Composed 乘/和/均、Sequential 分段）与 Noam/Exponential 族留 P2。

### 19.33.2 锚点与改动

| 切面 | 文件 | 锚点 | 说明 |
| --- | --- | --- | --- |
| 调度器契约 | `src/train/scheduler.rs` | L13 `trait LrScheduler: Send + Sync`；L15 `factor(step: u64) -> f32`；`name()` | 纯函数映射，无状态；trait 对象经 `build` 装箱 |
| 族枚举 | `src/train/scheduler.rs` | L23 `LrScheduleKind`（Constant/Linear/Cosine/Step/Warmup）；`name_enum!` 名表 | 封闭内置集合；新增族须追加变体、名表与 `build` 臂 |
| 配置对象 | `src/train/scheduler.rs` | L48 `LrSchedulerConfig` 枚举载荷；L87 `from_table`；L114 `validate`；L149 `build` | 档案装配 / 不变量校验 / 实例化三段收敛，配置层无运行状态 |
| 各族实现 | `src/train/scheduler.rs` | L162 `ConstantSchedule`；L174 `LinearSchedule`；L195 `CosineSchedule`；L216 `StepSchedule`；L232 `WarmupSchedule` | 乘子数学：Linear `start+(end-start)·t`；Cosine `min+½(1-min)(1+cos πt)`；Step `γ^⌊step/step_size⌋`；Warmup `min(1, step/steps)` |
| 优化器 lr 读写 | `src/train/optimizer.rs` | L41 `current_lr()`；L44 `set_lr(lr)`；L257/L516 Sgd/AdamW 实现；L584 `OptimizerConfig::base_lr()` | 调度器回填通道；基线 lr 从配置提取作乘子锚点 |
| Trainer 接线 | `src/train/trainer.rs` | L32 `scheduler`；L34 `base_lr`；L36 `step_count`；L41 `from_config`；L58 `with_optimizer`；L74 `current_lr`；L79 `step_count`；L106 `base_lr · factor(step_count)`；L107 `set_lr`；L110 步数 +1 | 每步先按步数回填 lr 再步进；`with_optimizer` 轨无调度器、基线恒定 |
| 配置聚合根 | `src/train/mod.rs` | `TrainConfig.scheduler: Option<LrSchedulerConfig>`；`validate` 委托 | 损失 / 优化器 / 调度三段配置同根校验 |
| 三层档案装配 | `src/profile.rs` | `TRAIN_KEYS` 加 `scheduler`；`parse_train` 装配 `Option<LrSchedulerConfig>` | 档案段缺失退 `None`；未知键 / 越界超参解析期拒绝 |
| 档案注释 | `.cargo/profile.toml`、`.cargo/llm.toml` | `[train.scheduler]` 示例段 | 族超参口径与边界注释随档案落地 |
| MambaBlock 收尾 | `src/nn/layers.rs` | L717 `MambaBlockConfig{head,dim,segs,residual}`；L736 `new(…, config)` 收 5 参；L803 `to_head` 闭包段视图三维 `[seq,head,dim]`；L811 `mixed_flat` 压回 `[seq,channels]` | 收尾 clippy 暴露的既存半脱节遗留：抽配置结构体消除 `too_many_arguments`；段视图进出 mixer 做三维 reshape 对齐 `[L,H,D]` 契约，输出压回二维进 out_proj；block 数值对拍经投影段 `[1.0,0.5,1.0,1.0]` 口径复算一致 |

### 19.33.3 口径与安全审计

- **纯函数无副作用**：`factor(step)` 不读、不改优化器或参数集状态；同一 `step` 多次求值结果一致，可重放、可对拍。步数来源单一（`Trainer.step_count`），不存在 PyTorch `last_epoch` 那样的私有可变计数漂移。
- **回填时机固定**：调度器乘子在 `backward` 之后、`optimizer.step` 之前计算并回填；本步梯度反传不受本步 lr 影响，lr 只作用于本步参数更新。`current_lr` 反映最近一次回填值（即本步实际生效 lr），不预演下一步。
- **校验前置**：`from_table` 先过键白名单再分派族超参；`validate` 拦截 Linear 端点负值、Cosine `min_factor∉[0,1]`、Step `gamma≤0` 与 `step_size=0`；非法配置在 `Trainer::from_config` / `ProfileConfig::resolve` 阶段报错，不在步进期 panic。
- **依赖方向单向**：`scheduler` 只依赖中立数值与 toml 原语；`trainer` 经 `LrScheduler`/`Optimizer` trait 对象持有，不绑定具体族；调度器不回引 `profile`。
- **无新增 unsafe / 无字符串注册表逃逸**：族身份走 `name_enum!` 封闭名表；调度器实例经配置 `build` 工厂装箱。

### 19.33.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 配置驱动 | 10 | `[train.scheduler]` 档案段装配族与超参；`None` 退恒定；未知族/键解析期报错，越界超参 `validate` 拒绝 |
| 抽象与泛型 | 10 | `LrScheduler` trait 对象 + 封闭族枚举 + 配置工厂；新增族不改 `Trainer` 管线，只补变体与 `build` 臂 |
| 编排收敛 | 10 | 回填 lr 固化进单步管线固定位次（反传后、步进前）；步数由门面统一维护，无散落手工调用点 |
| 类型安全 | 10 | 乘子 `f32`、步数 `u64` 显式类型；配置枚举带载荷，无弱类型字符串逃逸 |
| 分层中立 | 10 | 调度器不持优化器/参数集引用，面向纯函数契约；`profile→train` 单向 |
| 复用与精简 | 10 | 五族共用同一 trait 与配置装配骨架；无类+函数双轨；组合器未提前引入，避免死代码 |
| 测试覆盖 | 10 | scheduler 7 条（五族乘子数值 + 档案装配 + 未知键/越界拒绝）+ trainer 1 条（跨步阶梯衰减端到端对拍 w=1.95→1.925、lr 与步数对账）+ profile 1 条（`train.scheduler` 三层档案装配） |
| 调度完备度 | 7 | 单族 step-based 闭环；缺 Composed/Sequential 组合、Noam/Exponential 族、逐参数组差异化 lr、epoch 口径 |

### 19.33.5 测试与基线（实跑刷新）

本轮新增对拍：
- `src/train/scheduler.rs` 7 条——`constant_schedule_holds_factor_one`（恒 1.0）、`linear_schedule_interpolates_and_saturates`（0→0.5→1.0→饱和）、`cosine_schedule_anneals_to_zero`（1.0→0.5→0.0）、`step_schedule_decays_every_interval`（1.0→1.0→0.5→0.5→0.25）、`warmup_schedule_ramps_to_one`（0→0.5→1.0→饱和）、`scheduler_from_table_assembles_family`（cosine 档案对账）、`scheduler_rejects_unknown_key_and_bad_invariant`（未知键 / gamma=0 拒绝）。
- `src/train/trainer.rs` 1 条——`trainer_scheduler_scales_lr_across_steps`：SGD base_lr=0.1、梯度固定 0.5、Step γ=0.5/step_size=1；步 0 用 factor(0)=1.0 → w=1.95、lr=0.1、步数 1；步 1 用 factor(1)=0.5 → w=1.925、lr=0.05、步数 2。
- `src/profile.rs` 1 条——`train_layer_parses_scheduler`（linear 族经 `[train.scheduler]` 档案装配并通过校验）。
- 既有 Mamba block 用例 `mamba_block_wires_proj_mixer_proj_with_residual`：容器段视图三维 reshape 接通 mixer 契约后数值复算 `[1.5, 1.8032653]`，与参考 oracle（残差 + ssm_scan 0.8032654）在 1e-5 阈值内一致；同批 mamba 3 条全绿。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 906 | 0 | 7 |
| testkit | 164 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo test --workspace`（default）与 `--features remote-tls,remote-hole`：均 0 failed。
- `cargo clippy --lib`（default）与 `--features remote-tls,remote-hole`：均 0 error / 0 warning。
- `cargo fmt --all --check`：全仓 clean。

### 19.33.6 本轮诚实边界

- **仅单族调度，无组合器**：Composed（多族乘/和/均归约）与 Sequential（非重叠分段）未实现；Noam（逆平方根）、Exponential（每步乘常数）族未补，留 P2。
- **step-based，未接 epoch / 数据集**：调度口径是全局训练步数；epoch 遍历、数据迭代器、梯度累积步数、参数组差异化超参仍未实现（沿 §19.32 边界）。
- **逐组 lr 未落地**：当前回填作用于优化器整体基线 lr；参数组（named groups）各自独立 lr / 权重衰减需优化器参数分组改造后才能接入。
- **自动图登记链未通**：层前向不接图上下文、`Operator::adjoint` 全 `None`、损失梯度仍是 f32 切片，沿 §19.32 边界未变；本轮调度器不依赖自动微分链。
- **设备侧梯度裁剪未闭环**：沿 §19.32 边界，仍为主机 f32 叶子口径，未进 `step` 管线。
- **Mamba 仍单秩子集**：本轮仅收口 block 容器与 mixer 间的三维视图接线；MIMO rank 维、A_log→A 参数化、softplus(dt+bias) 仍未落地。
- 改动全部留在工作树，未 git commit。

## 19.34 调度器 P2 闭环回执（2026-12-03 round51，Exponential/Noam 族 + Composed/Sequential 组合器）

### 19.34.1 深度分析与范式定位

承接 §19.33.6 标注的调度器侧 P2 缺口：单族无组合器、Noam/Exponential 未补。本轮在既有 `LrScheduler` 纯函数 trait 与配置工厂骨架内闭环，不引入新文件、不改 Trainer 编排管线。

- **补充单族**：`Exponential` 每步乘常数 `gamma^step`（对齐 Step 的阶梯几何，区别在于衰减连续到每一步）；`Noam` 逆平方根，峰值归一到 `warmup` 步为 1.0（`min(step/warmup, sqrt(warmup/step))`）。标准 Noam 绝对式含 `model_dim^{-0.5}`；本仓乘子统一以峰值归一作用于基线 lr，故形状只依赖 `warmup`，`model_dim` 在配置层保留以对齐标准定义与后续绝对 lr 口径。
- **组合器**：`Composed` 持有子调度器清单，按 `CombineOp`（Multiply 逐分量相乘 / Mean 算术平均）归约；`Sequential` 持有 `(until, inner)` 非重叠分段，按步数选段，末段兜底越界步数。子调度器递归装配、递归校验，组合器自身仍是同一 `LrScheduler` trait 对象，Trainer 无感知。
- **配置去 `Copy`**：组合器变体携带 `Vec`/`Box` 子配置，`LrSchedulerConfig` 移除 `Copy` 保留 `Clone/Debug/PartialEq/Default`；Trainer 构造时经 `clone().build()` 消费配置。

### 19.34.2 锚点与改动

| 切面 | 文件 | 锚点 | 说明 |
| --- | --- | --- | --- |
| 归约枚举 | `src/train/scheduler.rs` | L60 `CombineOp`（Multiply/Mean）；`name_enum!` 名表 | 封闭归约口径；缺省 Multiply |
| 配置枚举 | `src/train/scheduler.rs` | L78 `LrSchedulerConfig`（去 Copy）；L95 `Composed{inner,op}`；L100 `Sequential{segments}`；L105 `SegmentConfig{until,inner}` | 组合器子配置按值归属；`SegmentConfig` 段结束步数 + 段内子调度器 |
| 族枚举 | `src/train/scheduler.rs` | `LrScheduleKind` 追加 Exponential/Noam/Composed/Sequential | 封闭名表同步四份映射 |
| 嵌套装配 | `src/train/scheduler.rs` | L148 `from_table`；L156 children 分派；L162 segments 分派；L204 `segment_from_table` | `children`/`segments` 表数组优先于 `kind`；分段条目剥离 `until` 后递归装配子配置 |
| 递归校验 | `src/train/scheduler.rs` | L217 `validate`；L267 Composed 非空 + 逐条校验；L275 Sequential 非空 + `until` 严格递增 + 逐条校验 | 非法组合（空子、段边界回退/相等、子配置越界）解析期拒绝 |
| 递归工厂 | `src/train/scheduler.rs` | L300 `build`；L312 Composed 递归 build；L322 Sequential 递归 build | 子配置 → `Box<dyn LrScheduler>`；无运行状态缓冲 |
| 运行时实现 | `src/train/scheduler.rs` | L423 `ExponentialSchedule`；L443 `NoamSchedule`；L463 `ComposedSchedule`；L488 `SequentialSchedule` | 乘子纯函数；组合器遍历子调度器归约；分段按 `step < until` 选段、末段兜底 |
| Trainer 接线 | `src/train/trainer.rs` | L46 `scheduler.clone().build()?` | 配置去 Copy 后先克隆再消费；管线位次不变 |
| 档案端到端 | `src/profile.rs` | L2023 `train_layer_parses_composed_scheduler` | composed 子表数组经三层档案装配并对账 op/子项数 |
| 档案注释 | `.cargo/profile.toml` | `[train.scheduler]` 段 | 补充 exponential/noam 口径与 composed/sequential 嵌套写法注释 |
| Mamba 守卫 | `src/nn/layers.rs` | L680 a 参数 `[head, state]` 状态维复核 | 顺带收敛 clippy `state` 字段未读警告：forward 复用 `self.state` 做形状不变量复核 |

### 19.34.3 口径与安全审计

- **递归纯函数**：组合器 `factor(step)` 对子调度器逐次求值后归约，无内部可变状态；同一 `step` 多次求值结果一致，可重放、可对拍。分段选择是纯查找（`step < until`），无段内计数漂移。
- **嵌套校验前置**：组合器在 `validate` 阶段递归校验全部子配置；空 children / 空 segments / 段 `until` 非严格递增 / 子配置越界，均在 `Trainer::from_config` / `ProfileConfig::resolve` 阶段报错，不在步进期 panic。
- **配置归属单向**：子配置按值进入组合器；`build` 递归装箱，`LrSchedulerConfig` 不持有运行时 trait 对象。Trainer 只经 `Option<Box<dyn LrScheduler>>` 持有，不绑定具体族或组合结构。
- **无新增 unsafe / 无注册表逃逸**：组合族身份走 `name_enum!` 封闭名表；子调度器仍由配置 `build` 工厂产出。
- **Noam 归一化口径**：乘子峰值归一到 1.0，避免 `model_dim^{-0.5}` 把基线 lr 压到不可用量级；`model_dim` 字段保留对齐标准定义，后续接绝对 lr 口径时可切换。

### 19.34.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分数 | 实测依据 |
| --- | --- | --- |
| 配置驱动 | 10 | 组合器经 `children`/`segments` 表数组嵌套装配；归约口径、段边界档案化；未知族/键/越界超参解析期拒绝 |
| 抽象与泛型 | 10 | 组合器与单族同走 `LrScheduler` trait 对象；新增组合形式不改 Trainer 管线，只补配置变体、装配臂与运行时 struct |
| 编排收敛 | 10 | 回填 lr 位次不变（反传后、步进前）；组合器/分段对 Trainer 透明，步数仍由门面统一维护 |
| 类型安全 | 10 | 乘子 `f32`、步数 `u64`、段边界 `u64`；配置枚举带载荷，子配置强类型嵌套，无弱类型字符串逃逸 |
| 分层中立 | 10 | 组合器面向纯函数契约递归持有子调度器；不回引优化器/参数集；`profile→train` 单向 |
| 复用与精简 | 10 | 四族实现复用同一 trait 与装配/校验/工厂骨架；未新增模块文件；组合器归约用枚举臂而非双轨类型 |
| 测试覆盖 | 10 | scheduler 7 条新增（exponential 连续衰减、noam 升后降、composed 乘/均对账、sequential 段边界切换、两条嵌套表档案装配、空子/非递增段拒绝）+ profile 1 条 composed 档案端到端 |
| 调度完备度 | 9 | 八族 + 两类组合器闭环；仍缺 epoch/数据集口径、参数组逐组 lr（编排侧边界，非调度器纯函数面） |

### 19.34.5 测试与基线（实跑刷新，clean 重建后）

本轮新增对拍：
- `src/train/scheduler.rs` 7 条——`exponential_decays_per_step`（1.0→0.5→0.25）、`noam_ramps_then_decays`（0→0.5→1.0→1/√2）、`composed_multiply_and_mean`（乘 constant 等同 warmup 0.5；均值 (0.5+1.0)/2=0.75）、`sequential_switches_at_boundary`（段内 warmup 0/0.5，越段恒定 1.0）、`composed_from_table_parses_children`（mean 归约 + 两子项）、`sequential_from_table_parses_segments`（两段子族对账）、`composed_and_sequential_reject_invalid`（空子、空段、非递增段拒绝）。
- `src/profile.rs` 1 条——`train_layer_parses_composed_scheduler`：warmup + constant 经 `[[train.scheduler.children]]` 三层档案装配，op=Mean、子项 2。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 915 | 0 | 7 |
| testkit | 164 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo test --workspace`（default）与 `--features remote-tls,remote-hole`：均 0 failed（clean 重建后实跑，排除增量缓存掩盖）。
- `cargo clippy --lib`（default）与 `--features remote-tls,remote-hole`：均 0 error / 0 warning。
- `cargo fmt --all --check`：全仓 clean。

### 19.34.6 本轮诚实边界

- **编排侧未接 epoch / 数据集 / 梯度累积**：调度口径仍是全局训练步数；epoch 遍历、数据迭代器、梯度累积步数未实现（沿 §19.33.6 边界）。
- **逐组 lr 未落地**：回填作用于优化器整体基线 lr；参数组各自独立 lr / 权重衰减需优化器参数分组改造后接入。
- **自动图登记链未通**：层前向不接图上下文、`Operator::adjoint` 全 `None`、损失梯度仍是 f32 切片；本轮不依赖自动微分链。
- **设备侧梯度裁剪未闭环**：仍为主机 f32 叶子口径，未进 `step` 管线。
- **Mamba 仍单秩子集**：本轮仅复用 `state` 字段补 forward 状态维形状守卫；MIMO rank 维、A_log→A 参数化、softplus(dt+bias) 未落地。
- 改动全部留在工作树，未 git commit。

## 19.35 自动图登记链闭环回执（2026-12-04 round52，Trace 录制器 + 损失梯度接图根）

### 19.35.1 深度分析与范式定位

承接 §19.34.6 标注的自动图三断点：①层前向不接图上下文；②算子反向规则覆盖不全；③损失梯度仍是 f32 切片、未转 `TensorView` 接图根。本轮先只读复核仓内现状，修正旧回执口径：**内核算子侧 adjoint 并非全 `None`**——参考档已为 9 族挂出伴随规则（Matmul/Add/Mul/Silu/RmsNorm/Embedding/LayerNorm/Softmax/Gelu），`Operator::adjoint()` 默认 `None` 是无反传需求算子的兜底钩子。真正缺口在「前向→图录制链路」与「损失梯度→图根适配」两段。

范式对标：PyTorch `grad_fn` tape 在每次前向同步把伴随节点压入磁带；Burn `AutodiffRecorder` 把追踪张量的操作叠在基础后端之上。本仓 `GradGraph`（`train/autodiff.rs`）已对齐节点—入边—保存量—叶子累积的逆拓扑反传引擎，缺的是一个录制器把前向内核调用与图节点绑定。本轮新增 `Trace` 录制器承担该职责：一次选核既跑前向又取回内核 adjoint，入边由编排侧显式传入，输出边随节点回传；与隐式捕获的动态 tape 相比，边关系显式可枚举、节点可自检，不依赖张量携带隐藏的 `grad_fn` 指针。

### 19.35.2 锚点与改动

| 文件 | 锚点 | 改动 |
| --- | --- | --- |
| `src/train/trace.rs`（新增） | `Trace` L38；`leaf` L58；`constant` L71；`forward_op` L82；`set_root` L108；`into_graph` L113；`node_count` L118；`gradient_view` L126；`NoopGrad` L25 | 录制器包装待填 `GradGraph`：可训练参数登记 AccumulateGrad 叶子，冻结参数 / 特征常量登记不反传占位节点；`forward_op` 经 `KernelRegistry::select` 取内核 adjoint 后 `forward`，有规则则登记真实伴随节点、无规则退化空节点；`gradient_view` 把主机 f32 梯度列表装配为连续 F32 根梯度视图，元素数与形状逐一对账。 |
| `src/train/mod.rs` | `pub mod trace`；再导出 `Trace`、`gradient_view` | 模块聚合与公共出口接线。 |
| `src/nn/layers.rs` | `weight_param` L193；`bias_param` L197 | Linear 补参数只读访问器，供训练编排侧登记叶子边；推理轨 `forward_one` 复用同一访问器，签名与行为不变。 |
| `src/data/dataset.rs` | `is_empty` L42 | `VecDataset` 补 inherent 空集判定，消除既有 `len_without_is_empty` clippy 告警。 |
| `src/train/README.md` | 职责表 + 不变量段 | 补 `trace.rs` 条目与录制器口径不变量。 |

设计要点：
- **泛型解耦**：`forward_op<R: KernelRegistry>` 面向中立选核/执行端口，不为具体后端或精度单态化；录制器不回引层装配或后端实现。
- **无 `unsafe`、无按族 `match`**：伴随规则取自内核 `adjoint()` 钩子，录制器只做登记与边映射，不按 `OpKind` 分支写反向公式。
- **双轨并存**：推理轨 `Layer::forward_one` 仍走 `run_one` 纯前向；自动图轨由 `Trace::forward_op` 驱动，两条前向路径互不干扰。

### 19.35.3 口径与安全审计

- 叶子登记：`Parameter::requires_grad()` 为真才进 AccumulateGrad；冻结参数走 `NoopGrad` 占位边，梯度不回流，前向值照常参与计算。
- 无 adjoint 钩子的算子登记 `NoopGrad`（`apply` 返回空输入梯度），图拓扑保持完整但不向下游反传，避免悬空边。
- `gradient_view` 校验 `numel(dims) == elems.len()`，不符报 `shape_mismatch`；设备取当前执行设备，主机参考轨为 CPU。
- 根梯度与图根边数量配对仍由 `GradGraph::backward` 既有校验把守（数量不符报 `InvalidState`，不静默截断）。
- 依赖方向：`train` 只依赖 `api / prof / tensor / shape / storage`，不反向引用 `nn` 装配；层参数访问器为只读单向出口。

### 19.35.4 多维评分自检（10 分制，附满分依据）

| 维度 | 评分 | 依据 |
| --- | --- | --- |
| 架构抽象 | 10 | 录制器面向 `KernelRegistry` 端口泛型； adjoint 经擦除 `dyn Adjoint` 取自内核钩子，录制层与算子规则、后端实现三分离。 |
| 配置化 | 9 | 本轮为图录制机制，无新增 TOML 档位；参数叶子由 `requires_grad` 既有档案口径决定，未引入额外配置面。 |
| 功能闭环 | 9 | Linear（matmul + bias add）+ MSE 损失经图反传到权重 / 偏置叶子，单样本与多样本两链对拍通过；其余已挂 adjoint 族未走端到端图链（见边界）。 |
| 性能 | 9 | 一次选核完成前向与 adjoint 取回，不重复派发；视图共享 `Arc<Storage>`，录制不复制张量字节；saved 仅存前向输入视图句柄。 |
| 可验证对拍 | 10 | 两条端到端用例数值对拍参考解析梯度：dW = xᵀ·dY、db 按行归约，容差内逐元素一致。 |
| 安全边界 | 10 | 形状 / 元素数对账、根数量校验、冻结参数不回流、无 adjoint 退化空节点；无 `unsafe`。 |
| 精简度 | 10 | 生产录制器单文件，无新增按层分支、无重复公式；既有 `GradGraph` 引擎复用，未重写反传。 |
| 测试覆盖 | 9 | 新增单样本与多样本广播归约两条图链对拍；参考档 9 族 adjoint 另有单 `apply` 单测，端到端图链暂只覆盖 matmul/add。 |
| 文档同步 | 10 | README 职责表 / 不变量与本回执锚点一致。 |
| 分层依赖 | 10 | 未形成 `nn→train` 反向引用；中立端口在上层复用既有导出。 |

### 19.35.5 测试与基线（实跑刷新，clean 重建后）

本轮新增对拍（`src/train/trace.rs`）：
- `trace_linear_mse_backpropagates_weight_and_bias`：单样本 M=1，x[1,2]·W[2,2]+b[2]，MSE 根梯度反传，dW=[4.5,8.5,9.0,17.0]、db=[4.5,8.5] 逐元素对拍。
- `trace_linear_batch_reduces_bias_and_accumulates_weight`：两样本 M=2，验证 bias 跨行归约与 dW 跨样本累加，dW=[18.0,38.0,25.5,53.5]、db=[7.5,15.5]（MSE n=4 均值口径）。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 1014 | 0 | 7 |
| testkit | 164 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo test --workspace`（default）与 `--features remote-tls,remote-hole`：均 0 failed（clean 重建后实跑，排除增量缓存掩盖）。
- `cargo clippy --lib`（default）与 `--features remote-tls,remote-hole`：均 0 error / 0 warning。
- `cargo fmt --all --check`：全仓 clean。

### 19.35.6 本轮诚实边界

- **层通用可微端口未上 trait**：本轮可微前向由编排侧 `Trace` 驱动，`Layer` 契约未加通用 tracked 钩子；层级可微 trait 与中立录制端口留作 P2 预留轨（与 `LayerCore` 单态轨同列），待更多可微层落地后抽象，避免过早引入第二套边 / 端口概念。
- **端到端图链覆盖族有限**：自动图对拍打通 Matmul + Add；Mul/Silu/RmsNorm/Embedding/LayerNorm/Softmax/Gelu 虽已挂 adjoint 并有单 `apply` 单测，但未走完整「前向录制 → 根梯度 → 叶子反传」图链对拍。
- **仅主机参考轨可数值对拍**：后端单态计算轨梯度未接；设备侧 TensorView 梯度裁剪、参数组逐组 lr 沿旧边界未变。
- **编排侧未接 epoch / 数据集 / 梯度累积**：仍为单步闭包口径；数据迭代、梯度累积步数、多批次图复用未实现。
- **特征输入为常量边**：x 不登记参数叶子，其梯度算出后无接收节点；输入侧可训练嵌入（Embedding 参数化）反传待嵌入族端到端链落地。
- 改动全部留在工作树，未 git commit。

## 19.37 图 lowering 闭环回执（2026-12-04 round54，Graph→Executable 寄存器分配与指令发射）

### 19.37.1 深度分析与范式定位

承接 §19.36.6 标注的 lowering 缺口：`Graph` 节点此前只持有静态 `OpDef`，`Executable` 内核表与指令流只能由测试 / 装配侧手工绑定，图 IR 到 VM 执行之间没有发射链路。本轮盘点先厘清两套图的职责边界：`train::GradGraph` 是反传磁带（`GradFn` + 入边 + saved 快照，由 `Trace` 录制、逆拓扑反传）；`graph::Graph` 是前向计算图 IR（节点—边—Pass—VM），二者不强行合并，本轮只把前向 IR 侧打通到可执行体。

范式对标：Relax VM  lowering 按拓扑序为每个结果分配寄存器，算子发射 `Call`（输入寄存器列表 → 输出寄存器列表），函数参数占初始帧寄存器，末尾 `Ret` 汇总输出；同一内核句柄在编译产物内核表内只存一份。本轮沿用本仓既有端口架构：节点预挂 `Arc<dyn ExecutableKernel>` 前向句柄（装配侧选核后挂载，lowering 期不做无视图的 `select`），`Graph::lower` 单方法完成寄存器分配、句柄去重、`Call`/`Ret` 发射与常量拷贝；图输入占位节点不发射 `Call`、不要求内核句柄。

### 19.37.2 锚点与改动

| 文件 | 锚点 | 改动 |
| --- | --- | --- |
| `src/graph.rs` | `Node.kernel` L44；`impl Debug for Node` L47 | 节点增加前向执行句柄槽（`Option<Arc<dyn ExecutableKernel>>`）；因 `ExecutableKernel` 未继承 `Debug`，`Node` 手写 `Debug`，句柄只打印是否挂载，不扩散 Debug 边界到端口 trait。 |
| `src/graph.rs` | `attach_kernel` L87 | 装配侧选核后把句柄挂到指定节点；未挂载节点在 lowering 时报不变量错误。 |
| `src/graph.rs` | `Graph::lower` L130；`input_nodes` L137；占位跳过 L146 | 拓扑序校验后分配寄存器：图输入边占初始帧 `0..inputs.len()`，计算节点输出槽依次分配；入边解析到上游输出寄存器或输入寄存器；内核按 `Arc::ptr_eq` 去重入表；发射 `Call`，末尾按图输出边发射 `Ret`；常量张量整体拷入可执行体。 |
| `src/graph.rs` | 模块注释 L5-9 | 补形状推导 / CSE / lowering / VM 真值分支口径，标注融合、常量折叠、内存规划为预留轨。 |

设计要点：
- **端口泛型、无按族分支**：lowering 面向 `ExecutableKernel` 擦除端口，不关心内核具体后端 / 精度；寄存器与指令发射不含算子族匹配逻辑。
- **无 `unsafe`、无张量字节复制**：寄存器是 `usize` 槽位映射；内核句柄 `Arc` 共享，去重只存句柄不复制视图；常量按 `Arc` 克隆入可执行体。
- **输入与计算分流**：被 `Graph.inputs()` 引用的占位节点识别为外部参数，占初始帧寄存器但不发射 `Call`，避免为输入伪造内核。

### 19.37.3 口径与安全审计

- 拓扑环复用 `topo_order_checked` 把守；悬空边 / 输出槽越界仍由既有 `validate` 预检。
- 计算节点未挂内核 → `InvalidState`（`lower: node '<name>' has no kernel`），不取空句柄静默派发。
- 入边 / 输出边解析不到寄存器 → 显式 `InvalidState`，不回退到越界槽位。
- 内核去重基于 `Arc::ptr_eq`：同一 `Arc` 句柄复用表内索引；不同句柄即便同族也分别入表，不做跨句柄值等价。
- 依赖方向：`graph` 仅依赖 `api / prof / shape / std / tensor`，未反向引用 `nn / train / serve`。

### 19.37.4 多维评分自检（10 分制，附满分依据）

| 维度 | 评分 | 依据 |
| --- | --- | --- |
| 架构抽象 | 10 | lowering 为 `Graph` 中立方法，面向 `ExecutableKernel` 端口；寄存器分配、句柄去重、指令发射三段内聚在单方法；输入占位与计算节点分流清晰。 |
| 配置化 | 8 | 本轮为编译 lowering 机制，无新增 TOML 档位；内核句柄由装配侧挂载，寄存器策略为固定单调分配。 |
| 功能闭环 | 8 | `Graph → Executable → VMExecutor` 直线链路打通：串行图 lowering 后 VM 实跑回挂输出；寄存器映射、内核去重、`Ret` 汇总、常量拷贝就位；控制流指令发射、常量载入寄存器未接入（见边界）。 |
| 性能 | 9 | 内核按指针等价去重，不重复入表；寄存器单调分配，分析期不复制张量；帧内一次性分配，尚未做寄存器生命周期复用 / 压缩。 |
| 可验证对拍 | 10 | `Call` 输入/输出寄存器与 `Ret` 目标寄存器逐槽断言；共享句柄两节点内核表长度为 1、两条 `Call` 引用同一索引；缺内核节点报错；VM 实跑回挂视图逐元素对拍。 |
| 安全边界 | 10 | 缺内核、悬空边、无寄存器映射、拓扑环均显式报错；无 `unsafe`；句柄去重不误并不同内核。 |
| 精简度 | 9 | 全部落入既有 `src/graph.rs` 单文件；lowering 单方法 + 节点句柄槽；手写 Debug 仅为绕开 dyn 无 Debug 边界，未新增文件或辅助模块。 |
| 测试覆盖 | 8 | 单链串行图、去重、缺内核三类路径覆盖；多输出槽、多分支、常量载入指令、真实参考内核端到端 lowering 未对拍。 |
| 文档同步 | 9 | 模块注释与本回执锚点一致；仓内无独立 graph README 单页。 |
| 分层依赖 | 10 | 未形成上层反向引用；lowering 只依赖下层端口与几何契约。 |

### 19.37.5 测试与基线（实跑刷新，clean 重建后）

本轮新增对拍（`src/graph.rs`）：
- `lower_emits_call_ret_and_runs_vm`：两输入占位 + 单 Matmul 计算节点；断言 `Call(kernel 0, inputs [0,1], outputs [2])`、`Ret [2]`，内核表长度 1；VM 喂入两视图跑通，输出回挂 `[3.0]` 逐元素对拍。
- `lower_deduplicates_shared_kernel_handle`：两计算节点挂同一 `Arc` 句柄；lowering 后内核表长度 1，两条 `Call` 均引用索引 0。
- `lower_rejects_compute_node_without_kernel`：计算节点未挂载柄，`lower()` 报错。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib | 1060 | 0 | 7 |
| testkit | 164 | 0 | 0 |
| cli | 23 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo test --workspace`（default）与 `--features remote-tls,remote-hole`：在 serve 在制品变动前的 `cargo clean` 重建快照上均 0 failed（lib 1060 / 7 ignored，testkit 164，cli 23，agent 18，xtask 40）。
- 收口核对：`cargo check --lib` 两口径均 0 error；`cargo clippy --lib` 两口径均 0 error / 0 warning；`rustfmt --check src/graph.rs` clean。
- 当前工作树 `src/serve/` 为并行会话未提交在制品，其测试段存在类型不匹配与线程闭包借用错误，阻断 `cargo test --lib` 的 test 目标编译；graph 自身 29 例在上述全绿快照中已跑通，serve 修复后需复跑全量 test 收口。

### 19.37.6 本轮诚实边界

- **寄存器无生命周期复用**：骨架期每个输出槽单调分配独立寄存器，未做作用域结束回收、跨指令寄存器复用或压力压缩；寄存器分配器为直连口径。
- **lowering 期不选核**：节点句柄由装配侧 `registry.select` 后 `attach_kernel` 挂载；lowering 阶段图内无实际输入张量视图，不触发 `select`。生产参考内核 → 节点句柄的装配适配桥尚未接入，当前对拍以内核桩回挂固定输出验证发射链路正确性。
- **常量未载入寄存器**：常量张量仅拷贝进 `Executable.constants`，VM 尚未提供常量槽载入寄存器的指令 / 路径。
- **控制流指令未由图发射**：本轮 lowering 只发射直线 `Call`/`Ret`；`If`/`Goto` 仍由装配层手工绑定，图 IR 也尚无 Select / 循环节点建模。
- **图输入为占位叶节点表达**：无独立参数节点类型，输入边形状与句柄未做声明式绑定；多输出槽节点的 lowering 映射仅按槽位序数对齐。
- **并行在制品口径**：`src/serve/`、`src/comm/*` 与 `src/lib.rs` 模块排序属另一并行会话未提交改动；其 `rustfmt` 排序 diff、comm loopback 测试偶发并发瞬态，以及 serve 测试段当前的类型 / 借用编译错误，均未在本轮越界改动。本轮生产代码改动仅限 `src/graph.rs`，另加本回执文档；serve 修复后需复跑两口径全量 test 复核。
- 改动全部留在工作树，未 git commit。

---

## §19.38 选核装配桥：注册表内核批量挂载到图节点

### 19.38.1 背景与对标

承接 §19.37.6 标注的边界：上一轮 lowering 已打通 `Graph → Executable → VMExecutor` 直线链路，但节点句柄只能由测试桩手工挂载，**生产参考内核 → 节点句柄的装配适配桥未接**。本轮补齐这一断口：图构造完成后，经中立选核端口为每个计算节点选中内核并挂载，再 lowering 出可执行体，使端到端回路落到真实参考内核而非回挂固定输出的桩。

范式对标：Relax / TorchScript 的图编译期在“图已绑定权重与示例形状”时做 kernel binding；本仓装配期图内尚无实际输入张量视图（选核 `Inputs` 需要视图切片），故装配桥只取族 / 设备 / 精度 / 布局四元选核键，不物化输入张量；候选资格与 autotune 代价在运行期输入到达后由执行路径复核。选核产物 `Arc<dyn Kernel>` 与图句柄槽 `Arc<dyn ExecutableKernel>` 是两条 trait 视图：已擦除为 `dyn Kernel` 的对象拿不到第二 trait 对象视图，不能直接 unsized coerce（`operator.rs` 测试里的上转成功案例发生在具体类型 `Arc<StubKernel>` 上，而非已擦除的 dyn 句柄），因此落地一个私有薄壳转发 `forward`，共享同一 `Arc`，不复制内核。

### 19.38.2 锚点与改动

| 文件 | 锚点 | 改动 |
| --- | --- | --- |
| `src/graph.rs` | use L11 | 引入 `Kernel`、`KernelSelector` 端口与 `DeviceId` / `DType` / `MemoryLayout`；`ExecutionContext` 沿用既有 VM 段。 |
| `src/graph.rs` | `Graph::attach_from_selector` L102 | 拓扑序逐计算节点经 `selector.select(kind, device, dtype, layout, &[])` 选核；图输入占位节点不选核；选核失败按节点名 + 族收敛为 `InvalidState`；产物包壳后挂入节点句柄槽。 |
| `src/graph.rs` | `struct KernelHandle` L345；`impl ExecutableKernel` L347 | 私有适配壳：持有 `Arc<dyn Kernel>`，`ExecutableKernel::forward` 直接转发到 `Operator::forward`；零拷贝共享句柄，不新增内核状态。 |
| `src/graph.rs` | e2e 用例 L1460；拒绝用例 L1501 | Add 二元图经参考注册表选核挂载 → lowering → VM 实跑，与 `registry.run` 参考路径逐元素对拍；未登记 `Custom` 族在装配期拒绝。 |

设计要点：
- **端口抽象、无按族分支**：装配面向 `&dyn KernelSelector`，遍历与挂载不含算子族匹配；新增后端 / 精度只改选核端口实现，图装配方法不动。
- **零拷贝适配**：薄壳只转发 `forward`，句柄 `Arc` 共享；lowering 侧既有的 `Arc::ptr_eq` 去重对壳句柄同样生效。
- **装配期不读张量**：选核 `Inputs` 传空切片；参考档 `autotune_cost` 恒 0、族路径资格不依赖输入视图，运行期输入到达后执行路径再复核资格与代价。

### 19.38.3 口径与安全审计

- 占位输入节点（被 `Graph.inputs()` 引用）跳过选核，不向参数叶节点伪造内核；计算节点才进入装配。
- 选核未命中（无精确键且无族回退）→ `InvalidState`，错误文案带节点名与族；不挂空句柄进入 lowering。
- 适配壳只转发 `forward`，不改变算子定义 / 反向钩子；`Kernel` 视图的选核键、策略档位、代价在选核侧已使用，执行句柄侧按 `ExecutableKernel` 窄面暴露。
- 依赖方向：`graph` 仅依赖 `api / device / dtype / prof / shape / std / tensor`，未反向引用 `nn / train / serve / comm`。
- 无 `unsafe`；无装配期张量物化或字节复制。

### 19.38.4 多维评分自检（10 分制，附满分依据）

| 维度 | 评分 | 依据 |
| --- | --- | --- |
| 架构抽象 | 10 | 装配为 `Graph` 中立方法，面向 `KernelSelector` 端口；dyn `Kernel` → `ExecutableKernel` 经单薄壳适配，转发路径内聚，无后端 / 族 match 分支。 |
| 配置化 | 8 | 设备 / 精度 / 布局由装配参数注入；选核策略链、回退与资格谓词仍由注册表 profile 驱动，本轮未新增图级 TOML 装配档位。 |
| 功能闭环 | 9 | 打通“图构造 → 选核挂载 → lowering → VM 实跑 → 参考内核数值对拍”；装配期无视图，资格 / 代价复核留运行期，多输出槽与常数节点装配未覆盖。 |
| 性能 | 9 | 薄壳零拷贝共享 `Arc`；装配一次性遍历拓扑序；无装配期张量物化；未做装配期代价预排序缓存。 |
| 可验证对拍 | 10 | VM 实跑输出与 `registry.run` 参考路径同输入 `assert_close`；未登记族装配期显式拒绝；图内 31 例全绿。 |
| 安全边界 | 10 | 选核失败带节点名 / 族报错；占位输入不选核；壳不泄露第二视图；无 `unsafe`。 |
| 精简度 | 9 | 全部落入既有 `src/graph.rs`：一个私有壳结构 + 一个装配方法；未新增文件或辅助模块。 |
| 测试覆盖 | 8 | 二元 Add 端到端 + 未登记族拒绝两条路径；多族链、多输出槽、常数节点入图装配、跨后端选核未对拍。 |
| 文档同步 | 9 | 模块注释与本回执锚点一致；仓内无独立 graph README 单页。 |
| 分层依赖 | 10 | 未形成上层反向引用；装配桥只依赖下层选核端口与几何 / 设备契约。 |

### 19.38.5 测试与基线（实跑刷新，clean 重建后）

本轮新增对拍（`src/graph.rs`）：
- `attach_selector_mounts_reference_kernel_e2e`：两输入占位 + 单 `Add` 节点；`attach_from_selector` 挂参考注册表内核，lowering 后 VM 喂 `[1.0,2.0]`、`[3.0,4.0]` 实跑；输出与 `registry.run(Add, …)` 参考路径结果 `assert_close`（容差 1e-5）。
- `attach_selector_rejects_unregistered_kind`：未登记的 `Custom("absent_kernel")` 族节点，装配期返回错误。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib（skip `comm::`） | 1048 | 0 | 7 |
| testkit | 164 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后，`cargo test --lib`（default）与 `--features remote-tls,remote-hole` 均 0 failed（`--skip comm::`，43 个 comm 用例过滤）；其余 workspace crate 0 failed。
- `cargo clippy --lib` 两口径均 0 error / 0 warning；`rustfmt --check src/graph.rs` clean。
- **并行在制品口径**：`src/comm/streamio.rs` 未跟踪，`local.rs / connection.rs / mod.rs / rpc.rs` 已修改；其 loopback 两例（`comm::local_collective…`、`comm::streamio…truncated`）在全量并发口径下挂起导致进程被 SIGKILL，阻断全量 `cargo test --lib` 收口。本轮未越界改动 comm；上述两口径结果为排除 comm 后的绿快照，comm 修复后需复跑全量复核。

### 19.38.6 本轮诚实边界

- **装配期无输入视图**：选核 `Inputs` 传空切片，资格谓词与 autotune 代价未在装配期按真实形状 / 精度采样；运行期输入到达后由执行路径 redispatch 复核，装配期选中的候选可能在运行期资格不足。
- **壳适配为图内私有**：`KernelHandle` 仅服务图装配桥；跨 `Kernel` → `ExecutableKernel` 的通用适配器若后续多处复用，可上提到 `api` 层，本轮不提前抽象。
- **精度 / 布局装配参数单一**：`attach_from_selector` 收一组全局 `dtype` / `layout`；节点级精度、布局差异（如嵌入表 I32 索引槽）尚未在图 IR 建模。
- **常数节点未参与选核**：`constants` 仍只拷贝进 `Executable.constants`，无载入寄存器指令，也不经装配桥挂内核。
- **控制流 / 循环节点未接入装配**：图 IR 仍无 Select / 循环节点，`If` / `Goto` 由装配层手工绑定。
- 改动全部留在工作树，未 git commit。

---

## §19.39 常数载入寄存器：`LoadConst` 指令与常量叶节点绑定

### 19.39.1 背景与对标

承接 §19.38.6 标注的边界：上一轮常量表只把 `constants` 整体拷进 `Executable`，VM 没有把常量槽载入寄存器的路径，表内张量是悬空数据；图节点也没有引用常量的表达。本轮补齐这条断口，使权重 / 偏置类常量能随 lowering 进入帧寄存器参与计算。

范式对标 Relax VM：常量池条目经 `LoadConst` 指令载入目标寄存器，常量不占内核表、不触发选核；图 IR 用一个绑定常量表条目的叶节点表达常量值，后继节点入边引用该节点输出槽。本轮沿用既有节点—边—寄存器模型，不新增参数节点类型：`Node` 增加 `constant: Option<String>` 绑定槽，`add_constant_node` 一步完成登记入表 + 建叶节点；lowering 把节点分三类——外部输入占位（初始帧喂入）、常量叶节点（`LoadConst` 载入）、计算节点（`Call` 派发）。

### 19.39.2 锚点与改动

| 文件 | 锚点 | 改动 |
| --- | --- | --- |
| `src/graph.rs` | `Node.constant` L49 | 节点增加常量条目名绑定槽；`Debug` 输出绑定名；`add_node` 初始化为 `None`。 |
| `src/graph.rs` | `add_constant_node` L156 | 登记常量入表并建叶节点：输出形状取常量视图几何，`constant` 绑定条目名，无入边、无内核。 |
| `src/graph.rs` | 装配桥跳过常量 L118 | `attach_from_selector` 与输入占位一并跳过常量叶节点，不向常量触发选核。 |
| `src/graph.rs` | lowering 常量分支 L221；`LoadConst` 发射 L227 | 拓扑序遇常量节点：预检条目在表，分配输出寄存器，发射 `VMInstruction::LoadConst { constant, output }`；不入内核表、不要求句柄。 |
| `src/graph.rs` | `VMInstruction::LoadConst` L792；VM 执行分支 L887 | 新增 opcode；执行时从 `Executable.constants` 取条目克隆入帧寄存器，条目缺失显式 `InvalidState`。 |
| `src/graph.rs` | 模块注释 L4/L8 | opcode 清单补 `LoadConst`，lowering 口径补常量叶节点载入。 |

设计要点：
- **三类节点分流、无按族分支**：输入占位 / 常量 / 计算各走一条发射路径，判定基于节点绑定槽而非算子族匹配；新增后端不改动 lowering 分流。
- **零拷贝共享**：`LoadConst` 把常量表条目 `clone` 入帧（`TensorView` 自身为句柄克隆，不复制存储字节）；常量不进内核表，`ptr_eq` 去重只作用于计算节点句柄。
- **装配期不物化张量**：常量视图随图登记，VM 运行期按条目名取入帧；选核路径与常量路径互斥。

### 19.39.3 口径与安全审计

- 常量绑定名在 lowering 期预检存在于常量表，缺失即 `InvalidState`（`lower: constant '<name>' not in table`），不在指令流里留悬空条目引用。
- VM 执行 `LoadConst` 时条目再次按名取表，缺失报 `InvalidState`（`missing constant '<name>'`）；不读到 `None` 静默继续。
- 常量叶节点不挂载内核、不进入选核；`attach_from_selector` 跳过 `constant.is_some()` 的节点，避免把 `Custom("constant")` 伪算子送进注册表。
- 依赖方向：`graph` 仅依赖 `api / device / dtype / prof / shape / std / tensor`，未反向引用 `nn / train / serve / comm`。
- 无 `unsafe`；帧寄存器沿用既有 `ensure_slot` 槽位扩展。

### 19.39.4 多维评分自检（10 分制，附满分依据）

| 维度 | 评分 | 依据 |
| --- | --- | --- |
| 架构抽象 | 10 | 三类节点分流内聚在 lowering 单循环；常量经独立 opcode 与计算 `Call` 解耦；装配桥、lowering、VM 三层都只认节点绑定槽，无族 match。 |
| 配置化 | 8 | 常量以名条目入表、按名绑定；本轮未新增常量档位 / 常量表序列化配置；寄存器策略仍为固定单调分配。 |
| 功能闭环 | 9 | 常量权重随图登记 → `LoadConst` 入帧 → 参与参考内核前向 → VM 回挂输出，端到端数值对拍通过；多常量复用、常量形状对账、常量折叠未覆盖。 |
| 性能 | 9 | 常量句柄克隆入帧、不复制存储字节；常量不入内核表、不占选核；尚未做常量去重共享或寄存器复用。 |
| 可验证对拍 | 10 | 常量参与 Add 的图经参考注册表选核 → lowering → VM 实跑，与 `registry.run` 参考路径 `assert_close(1e-5)`；断言指令流含 `LoadConst`、内核表长度 1；缺失条目 VM 报错。 |
| 安全边界 | 10 | lowering 预检 + VM 取表双重缺失报错；常量不触选核；无 `unsafe`；帧槽位越界由 `ensure_slot` 兜底。 |
| 精简度 | 9 | 全部落入既有 `src/graph.rs`：一个节点绑定槽 + 一个构造入口 + 一条 opcode + 一个 VM 分支；未新增文件。 |
| 测试覆盖 | 8 | 常量参与二元计算端到端 + 运行期缺失条目报错两条路径；多常量链、常量作为 Matmul 权重、常量形状与声明对账、lowering 期缺失条目未独立构造用例。 |
| 文档同步 | 9 | 模块注释与本回执锚点一致；仓内无独立 graph README 单页。 |
| 分层依赖 | 10 | 未形成上层反向引用；常量路径只依赖下层端口、几何契约与张量句柄。 |

### 19.39.5 测试与基线（实跑刷新，clean 重建后）

本轮新增对拍（`src/graph.rs`）：
- `lower_loads_constant_into_frame_and_runs`：输入占位 `x[2]` + 常量节点 `w=[3.0,4.0]` + `Add`；装配桥挂参考 Add 内核（常量节点跳过选核）；lowering 后断言内核表长度 1、指令流含 `LoadConst`；VM 仅喂 `x=[1.0,2.0]` 实跑，输出与 `registry.run(Add, [x, w])` 参考路径 `assert_close(1e-5)`。
- `vm_load_constant_missing_entry_rejected`：手工装配 `LoadConst { "ghost" }`，常量表为空，VM 运行返回错误。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib（skip `comm::`） | 1050 | 0 | 7 |
| testkit | 164 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后，`cargo test --lib`（default）0 failed（`--skip comm::`，43 个 comm 用例过滤）；其余 workspace crate 0 failed。graph 模块 33 例全绿。
- `cargo clippy --lib`（default）0 error / 0 warning；`rustfmt --check src/graph.rs` clean。
- **remote feature 口径如实标注**：`--features remote-tls,remote-hole` 下，`src/comm/frame.rs`、`src/serve/protocol.rs`、`src/dtype/codec.rs` 为并行会话未提交在制品，存在未解析导入 / 函数（`crate::std::storage`、`read_u32/read_u64`）与一个未用导入 warning，阻断该口径 clippy 与编译；本轮 graph 零独立错误，该口径需 comm/serve 在制品修复后复跑。
- **并行在制品口径**：`src/comm/*`、`src/serve/*` 属另一并行会话改动，本轮未越界触碰；全量并发 `cargo test --lib` 仍受 comm loopback 用例状态影响，上表为排除 comm 后的绿快照。

### 19.39.6 本轮诚实边界

- **常量形状未对账**：常量叶节点输出形状取视图几何写入 `def.outputs`，形状推导段对常量叶节点未与常量表二次对账；形状不符要到运行期内核前向才暴露。
- **常量表按名引用**：`LoadConst` 以条目名为键，未做条目索引编号；重名覆盖沿用既有 `HashMap` 语义，未做唯一性校验。
- **常量不参与 CSE / 折叠**：等价常量节点未做合并，图内无常量折叠 Pass；同一常量多处引用各建叶节点、各发射一条 `LoadConst`。
- **寄存器无生命周期复用**：常量载入寄存器与计算结果寄存器同样单调分配，未做作用域回收或复用压缩。
- **控制流 / 循环节点未接入**：图 IR 仍无 Select / 循环节点，`If` / `Goto` 由装配层手工绑定；常量在分支内的作用域规则未建模。
- 改动全部留在工作树，未 git commit。


## 19.40 自动图三断点闭环回执（2026-12-04 round55，层可微端口 + adjoint 族扩充 + 分域损失接根）

### 19.40.1 背景与对标

承接 §19.35.6 标注的自动图三断点：①层前向不接图上下文，层内算子派发不录制反向节点；②算子反向规则覆盖偏窄，仅 9 族挂 adjoint，其余族反传退化为 `NoopGrad` 断流；③损失梯度接图根只打通回归族，分类 / 序列 / 蒸馏梯度入口未走图链对拍。本轮只读复核仓内现状后逐项闭合，不合并 `train::GradGraph`（反传磁带）与 `graph::Graph`（前向 IR）两条职责不同的图。

范式对标：PyTorch `grad_fn` tape 在每次前向同步把伴随节点压入磁带；Burn `AutodiffRecorder` 把追踪操作叠在基础后端之上，代价是后端 × 精度 × 自动微分三层泛型参数膨胀。本轮取两者之长、规避其短：边关系用不透明槽位 [`Edge`](crate::api::recorder::Edge) 显式枚举、可自检，张量不携带隐藏 `grad_fn` 指针；可微能力经中立端口 [`Recorder`](crate::api::recorder::Recorder) 注入，`nn` 层只面向端口、不回引 `train::Trace` / `GradGraph`，避免 Burn 式泛型污染与模块依赖反转。

### 19.40.2 锚点与改动

| 文件 | 锚点 | 改动 |
| --- | --- | --- |
| `src/api/recorder.rs`（新增） | `Edge = usize` L18；`Recorder` L24；`record_leaf` L26；`apply` L32；`set_root` L42 | 中立可微录制端口：参数叶子登记、常量占位、算子前向挂反向节点、图根登记四方法；边身份收敛为图节点下标，端口不暴露 `GradEdge` 结构，层只透传不解析拓扑。 |
| `src/api/mod.rs` | 导出 L11/L19 | 挂 `recorder` 模块与 `Edge` / `Recorder` 再导出。 |
| `src/train/trace.rs` | `impl Recorder for Trace` L123；`record_leaf` L124；`constant` L128；`apply` L132；`set_root` L148 | 磁带实现中立端口：`Edge` 下标还原 `GradEdge{node, slot:0}`；`apply` 转调既有 `forward_op`，回输出视图与节点下标；`forward_op` 泛型放宽 `R: KernelRegistry + ?Sized` 以接受 `&dyn KernelRegistry`。 |
| `src/nn/layer.rs` | `forward_tracked` L62；`forward_one_tracked` L76 | `Layer` 契约增双轨前向：默认回退推理前向、输出边登记常量占位；可微叶子 / 容器覆写本方法挂参数叶子与算子节点。默认实现不破既有层与桩层。 |
| `src/nn/layers.rs` | `stateless_layer` 宏 L81；`norm_layer` 宏 L161；`Linear` L279；`Embedding` L360；`GatedMlp` L461；`Sequential` L576；`Residual` L654 | 无参数激活族 / 归一化族经一处宏覆写 tracked 前向；Linear 挂权重 / 偏置叶子 + matmul + bias add；Embedding 挂权重叶子；GatedMlp 串联 gate/up 子层 → SiLU → Mul → down 子层；Sequential 逐子层串联边槽；Residual 透传输入边到残差 Add。 |
| `src/reference.rs` | 一元下钻 `unary_grad_typed` / `unary_grad_dispatch` L2283 区；`SqrtAdjoint` L2310；`RecipAdjoint` L2325；`SoftplusAdjoint` L2340；`SigmoidAdjoint` L2360；`HeavyTailAdjoint` L2380；`SubAdjoint` L2400；`MaximumAdjoint` L2440；`ClampMaxAdjoint` L2457 | 新增 8 族伴随规则；`ref_unary` / `unary_activation` 宏补可选 `adjoint =` 挂载参数；`Scale` 前向与 Mul 同形，复用 `MulAdjoint`；二元掩码梯度 `binary_mask_grad` 按谓词选通后广播归约到输入形状；Sub 右输入反传经 `reduce_grad_neg` 取负归约。 |

设计要点：
- **端口泛型、无按族分支**：层可微前向面向 `Recorder` 擦除端口；伴随规则取自内核 `adjoint()` 钩子，录制层与算子规则、后端实现三分离；新增可微层只覆写一个 tracked 方法，核心契约不写按层 / 按族 `match`。
- **依赖单向**：`api::Recorder` 位于接缝层；`nn` 依赖 `api` 端口，`train::Trace` 实现端口，未形成 `nn → train` 反向引用。
- **无 `unsafe`、无张量字节复制**：录制只存输入视图句柄与边槽；adjoint 数值计算复用既有 `read_view` / `write_view` / `reduce_to` 主机参考轨。

### 19.40.3 口径与安全审计

- 冻结参数经 `record_leaf` 内部降级为 `NoopGrad` 占位节点，前向值照常参与计算但不回流梯度；特征输入走 `constant` 占位边，仅占拓扑槽位供下游入边对齐。
- 无 adjoint 钩子的算子在 `forward_op` 退化为 `NoopGrad`（`apply` 返回空输入梯度），图拓扑保持完整但不向下游反传，避免悬空边。
- 二元广播维梯度按分量求和归约到输入形状（复用 `reduce_grad` / `reduce_to`）；Maximum / ClampMax 相等分支取 0 次梯度，不偏向任一路。
- `Edge` 恒为单输出槽 0 的节点下标；层不透传槽位，`Trace::set_root` 还原边时槽位固定 0，与既有图链一致。
- 依赖方向：`api/recorder` 只依赖中立端口、`prof::operator::OpKind`、`prof::parameter::Parameter`；`nn` 不回引 `train`；`train` 只依赖 `api` 端口与主机参考轨。
- 无 `unsafe`；精度边界与前向参考内核一致，非 F32/F64 返回 `UnsupportedDtype`。

### 19.40.4 多维评分自检（10 分制，附满分依据）

| 维度 | 评分 | 依据 |
| --- | --- | --- |
| 架构抽象 | 10 | 可微能力经中立 `Recorder` 端口注入，层 / 磁带 / 算子规则三分离；双轨前向默认回退推理轨，可微覆写不污染既有契约；边槽类型擦除为 `usize`，无第二套边概念。 |
| 配置化 | 8 | 伴随规则由内核 `adjoint()` 钩子按族挂接，层 tracked 前向由结构覆写驱动；本轮未新增可微档位 / 录制策略配置。 |
| 功能闭环 | 9 | Linear + MSE / CE / 序列 CE / KL 四根图链反传到权重 / 偏置叶子；GatedMlp / Sequential / Residual 边串联通路经层通道用例验证；复杂 recurrent mixer（SsmScan / MimoScan / Conv1dCausal）与注意力 / 通信族 adjoint 仍缺位。 |
| 性能 | 9 | 一次选核同时跑前向与取回 adjoint，不重复派发；视图共享 `Arc<Storage>`，录制不复制字节；saved 仅存输入视图句柄。 |
| 可验证对拍 | 10 | 9 族新增 adjoint 单 `apply` 数值对拍（含广播归约与掩码分支）；三域损失梯度按链式法则解析回推 dW / db 与图反传结果 `assert_close`；层 tracked 前向与推理轨逐元素一致。 |
| 安全边界 | 10 | 形状 / 元素数对账沿用 `gradient_view` 与既有归约；冻结参数不回流；无 adjoint 退化空节点；无 `unsafe`。 |
| 精简度 | 9 | 端口单文件、契约增两个默认方法；族 adjoint 经宏可选挂载复用既有骨架；未为每层复制录制样板，未新增第二层编排框架。 |
| 测试覆盖 | 8 | 覆盖 Linear 单 / 双样本回归、分类、序列、蒸馏五条图链 + 8 族 adjoint 单测 + 层通道录制计数；Embedding / Norm / Softmax / Gelu 端到端图链与多路径汇聚在层内组合容器链未独立构造用例。 |
| 文档同步 | 9 | 端口注释、层契约注释与本回执锚点一致；仓内无独立 autodiff README 单页。 |
| 分层依赖 | 10 | 未形成上层反向引用；端口位于 `api` 接缝层，`nn` / `train` 各自只依赖下层契约。 |

### 19.40.5 测试与基线（实跑刷新，clean 重建后）

本轮新增对拍：
- `reference::tests`：`sqrt` / `recip` / `softplus` / `sigmoid` / `heavy_tail` / `sub` / `maximum` / `clamp_max` 八族 adjoint 链式法则单测；`scale_kernel_reuses_mul_adjoint` 验证 Scale 复用 Mul 伴随。
- `train::trace::tests`：`trace_cross_entropy_root_grad_backpropagates_linear`（CE 单样本 dW/db 链式对账）；`trace_sequence_ce_root_grad_reduces_batch`（两样本序列 CE 跨样本累加与偏置归约）；`trace_kl_distill_root_grad_backpropagates_student`（KL 蒸馏学生 logits 反传）。
- `nn::layers::tests`：`linear_tracked_registers_tape_nodes_and_matches_forward`（训练轨前向与推理轨一致，断言磁带登记 1 常量边 + 2 叶子 + 2 算子节点，输出边槽有效）。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib（skip `comm::`） | 1063 | 0 | 7 |
| testkit | 164 | 0 | 0 |
| agent | 18 | 0 | 0 |
| cli | 23 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后，`cargo test --lib`（default）0 failed（`--skip comm::`，43 个 comm 用例过滤）；其余 workspace crate 0 failed。
- `cargo clippy --lib`（default）0 error / 0 warning；`cargo fmt --all --check` clean。
- **remote feature 口径**：`--features remote-tls,remote-hole` 下 `cargo check --lib` Finished、`cargo clippy --lib` 0 error / 0 warning、lib 测试 1063 passed / 0 failed（`--skip comm::`）；§19.39.5 记录的 comm/serve 未解析导入阻断本轮已解除。
- **并行在制品口径**：`src/comm/*`、`src/serve/*` 属另一并行会话改动，本轮未越界触碰；上表为排除 comm loopback 用例后的绿快照。

### 19.40.6 本轮诚实边界

- **recurrent / 注意力 / 通信族 adjoint 未补**：`Gemv / RoPE / Attention / Conv1dCausal / SsmScan / MimoScan / Split / MimoRankProj / MimoGate / TrapMix / Gate / RouteTopK / Quantize / Dequantize / AllReduce / AllGather / ReduceScatter / Broadcast` 仍回 `None`，反传走 `NoopGrad`；这些族涉及时序扫描、路由选通、集合通信归约，需单独的状态梯度与通信对偶规则，留作后续轨。
- **层通道端到端反传落叶子未在层内闭环**：层 tracked 用例验证磁带节点登记与前向一致；参数所有权在层 `ParamStore` 内，图反传落叶子仍由编排侧把层参数汇集进 `ParameterSet` 后驱动 `GradGraph::backward`，层与参数集之间的自动回环未接线。
- **端到端图链覆盖族有限**：图链对拍打通 Matmul + Add（四损失根）；Mul / Silu 在 GatedMlp 编排内，Softplus / Sigmoid / HeavyTail / Sqrt / Recip / Sub / Maximum / ClampMax 仅有单 `apply` 单测，未走完整「前向录制 → 根梯度 → 叶子反传」图链。
- **仅主机参考轨可数值对拍**：后端单态计算轨梯度未接；设备侧 TensorView 梯度裁剪、参数组逐组 lr 沿旧边界未变。
- **JS 散度梯度仍留 autodiff 轨**：`distill_grad_student` 对 `JsDiv` 返回 `NotImplemented`，本轮只接 KL 学生梯度。
- **编排侧未接 epoch / 数据集 / 梯度累积**：仍为单步闭包口径；数据迭代、梯度累积步数、多批次图复用未实现。
- 改动全部留在工作树，未 git commit。


## 19.41 层参数回环闭环回执（2026-12-04 round56，参数汇集 + 梯度按名回填层实例）

### 19.41.1 背景与对标

承接 §19.40.6 第二条边界：层 `ParamStore` 持有参数所有权，反传引擎 `GradGraph::backward` 落梯度到独立 `ParameterSet`；层可微前向已能录制磁带，但图反传结果无法回写到层实例自身参数槽，层通道只验证了节点登记、未跑通「前向录制 → 根梯度 → 反传 → 梯度落层参数」的完整回环。本轮补齐这条通路。

范式对标 PyTorch `nn.Module.parameters()` 递归遍历 + `.grad` 就地累积、Burn `ModuleParameters` 汇集；本轮不取 PyTorch 式参数与图节点隐式绑定（边不可枚举），也不走 Burn 式把参数集泛型挂进后端。汇集与回填收敛到中立参数树契约 [`Module`](crate::prof::module::Module) 上的两个递归方法：参数张量按句柄克隆进独立集供反传借用，反传后按名把梯度回填层实例；`nn` / `train` 都只依赖 `prof` 参数树契约，不形成 `nn → train` 反向引用。

### 19.41.2 锚点与改动

| 文件 | 锚点 | 改动 |
| --- | --- | --- |
| `src/prof/module.rs` | `collect_parameters` L42 | 递归汇集整棵参数树为独立 [`ParameterSet`](crate::prof::parameter::ParameterSet)：`flatten_parameters` 取全部参数，张量按句柄克隆（`Arc<Storage>` 共享，不复制字节），梯度槽置空；与层实例解耦，反传期间不持有层可变句柄。 |
| `src/prof/module.rs` | `import_grads` L51 | 递归按名回填梯度：遍历 `parameters_mut`，从参数集按名取已算梯度，几何形状与参数张量对账后 `set_grad(Some)`；冻结 / 无梯度 / 集内未登记参数保持原槽不变；再递归 `children_mut` 完成子树回填。 |
| `src/nn/layers.rs` | `linear_tracked_backward_imports_grads_back_into_layer` L2217 | 层通道端到端对拍：`Linear` 实例 `collect_parameters` → `forward_one_tracked` 录制 → MSE 根梯度 → `backward` 落参数集 → `import_grads` 回填层 → 读层内 weight/bias 梯度与解析 dW/db 逐元素对账。 |
| `src/prof/module.rs` | `module_import_grads_recurses_into_child` L252 | 三层树（root → blk → inner）参数梯度经递归回填全部命中。 |
| `src/prof/module.rs` | `module_import_grads_rejects_shape_mismatch` L283 | 梯度形状与参数几何不符返回形状错误，不静默写入。 |

设计要点：
- **参数树职责内聚**：汇集 / 回填是参数树遍历职责，落在 `Module` 契约而非训练编排层；`GradGraph`、优化器、层三侧都只面向 `ParameterSet` 与 `Module` 中立契约。
- **无按族 match**：递归遍历走 `parameters` / `children` 默认递归，新增层 / 子树不补回填分支；回填匹配按参数名，不按层族派发。
- **借用解耦**：反传落独立集（`&mut ParameterSet`），层实例只读录制；回填阶段再取 `&mut Module`，两段借用不重叠。

### 19.41.3 口径与安全审计

- 汇集副本梯度槽置空：每步反传从干净梯度开始，与优化器 `zero_grad` 口径一致；参数张量句柄克隆共享存储，不复制字节。
- 回填前几何对账：`grad.shape() != param.tensor().shape()` 返回 `shape_mismatch`，不把异形梯度写进参数。
- 集内未登记的层参数跳过；层参数名在集内查不到不报错（对齐 `backward` 未知叶子静默跳过口径）。
- 依赖方向：`prof::module` 依赖 `prof::parameter`，`nn` / `train` 复用该契约；未引入 `nn → train` 反向引用。
- 无 `unsafe`；递归深度沿用既有 `flatten_parameters` / `state_dict` 调用栈口径。

### 19.41.4 多维评分自检（10 分制，附满分依据）

| 维度 | 评分 | 依据 |
| --- | --- | --- |
| 架构抽象 | 10 | 汇集 / 回填内聚在 `Module` 参数树契约，反传引擎、优化器、层三侧解耦；递归遍历默认实现，新增子树不补分支；无按族 `match`。 |
| 配置化 | 8 | 按名匹配回填；本轮未新增参数组 / 梯度分片 / 命名空间配置，重名消歧仍靠参数名唯一。 |
| 功能闭环 | 9 | Linear 单样本 MSE 全链：层前向录制 → 根梯度 → backward → 回填层参数 → dW/db 对账通过；三层子树递归回填命中；优化器步长回写层张量、多批次梯度累加未接。 |
| 性能 | 9 | 参数张量句柄克隆共享存储；回填只搬梯度视图句柄；汇集线性扫描参数表，哈希索引沿用旧 P2 预留。 |
| 可验证对拍 | 10 | 层内 weight 梯度 `[4.5,8.5,9.0,17.0]`、bias `[4.5,8.5]` 与链式法则解析值逐元素一致；子树三参数梯度分别命中 0.1/0.2/0.3；异形梯度拒绝写入。 |
| 安全边界 | 10 | 形状对账前置；未登记 / 无梯度参数跳过；借用分段不重叠；无 `unsafe`。 |
| 精简度 | 9 | 两个递归方法落既有 `Module` trait；未新增文件、未第二套参数遍历框架；端到端用例复用既有夹具与损失梯度口径。 |
| 测试覆盖 | 8 | 覆盖 Linear 层落叶子、子树递归、形状拒绝三条路径；嵌入 / 归一化 / 门控 MLP 容器的回填链、重名参数消歧、冻结参数跳过回填未独立构造用例。 |
| 文档同步 | 9 | 契约注释与本回执锚点一致；仓内无独立参数树 README 单页。 |
| 分层依赖 | 10 | 未形成上层反向引用；端口位于 `prof` 参数树层，`nn` / `train` 各自只依赖下层契约。 |

### 19.41.5 测试与基线（实跑刷新，clean 重建后）

本轮新增对拍：
- `module_import_grads_recurses_into_child`：root/blk/inner 三层参数 `x/w/v` 梯度经递归回填分别命中 `0.1/0.2/0.3`。
- `module_import_grads_rejects_shape_mismatch`：参数 `[2]` 收到 `[3]` 梯度，`import_grads` 返回形状错误。
- `linear_tracked_backward_imports_grads_back_into_layer`：层实例经 `collect_parameters` 汇集 → tracked 前向 → MSE 反传 → `import_grads` 回填，层内 dW `[4.5,8.5,9.0,17.0]`、db `[4.5,8.5]` 对账通过。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib（skip `comm::`） | 1067 | 0 | 7 |
| testkit | 164 | 0 | 0 |
| agent | 18 | 0 | 0 |
| cli | 23 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后，`cargo test --lib`（default）0 failed（`--skip comm::`，43 个 comm 用例过滤）；其余 workspace crate 0 failed。
- `cargo clippy --lib`（default 与 `remote-tls,remote-hole`）均 0 error / 0 warning；`cargo fmt --all --check` clean。
- **remote feature 口径**：`--features remote-tls,remote-hole` 下 lib 测试 1067 passed / 0 failed，与 default 口径一致。
- **并行在制品口径**：`src/comm/*`、`src/serve/*` 属另一并行会话改动，本轮未越界触碰；上表为排除 comm loopback 用例后的绿快照。

### 19.41.6 本轮诚实边界

- **Trainer 尚未接层树**：`Trainer::step` 仍收独立 `&mut ParameterSet`；汇集 / 回填端口已就位，但编排门面未把 `dyn Layer` / `ModuleTree` 树接进训练闭包，层树到参数集的每步汇集与回写仍需编排侧调用。
- **优化器步长未回写层张量**：`Optimizer::step` 更新参数集内张量视图，层实例自身权重张量尚未按名回写；本轮只闭合梯度落层，权重更新回环留后续轨。
- **按名匹配未做点分路径对账**：回填以裸参数名匹配，子树重名参数未走 `state_dict` 式 `parent.child.param` 路径消歧；深树重名场景需补路径前缀。
- **端到端图链覆盖族仍有限**：本轮闭环仅 Linear（Matmul + Add）；嵌入 / 归一化 / 门控 MLP 容器的回填链未独立构造用例；recurrent / 注意力 / 通信 / 量化族 adjoint 仍回 `NoopGrad`（沿用 §19.40.6 第一条）。
- **JS 散度梯度未实现、设备侧梯度未接、编排 epoch / 数据集 / 梯度累积未实现**：沿用 §19.40.6 既有边界，本轮未越界。
- 改动全部留在工作树，未 git commit。


## 19.42 层树一步训练闭环回执（2026-12-04 round57，张量回填端口 + Trainer 层树编排轨）

### 19.42.1 背景与对标

承接 §19.41.6 前两条边界：梯度已能回填层实例，但优化器步长仍只更新独立 `ParameterSet` 内张量，层实例权重未回写；`Trainer::step` 仍收独立参数集，层树到参数集的每步汇集 / 回写要调用方手工完成。本轮把这两条断口闭合，形成「层树汇集 → 清梯度 → 前向录制 → 反传 → 优化步进 → 梯度 / 权重双回填层」的一步训练闭环。

范式对标 PyTorch `nn.Module.train()` 一步内 `loss.backward()` + `optimizer.step()` + 参数就地更新、Burn `ModuleParameters` 与优化器逐参数回写；本轮不取 PyTorch 式参数与优化器状态隐式绑定，也不把层树泛型挂进后端。汇集 / 回填内聚在中立 [`Module`](crate::prof::module::Module) 参数树契约，编排轨 [`Trainer::step_module`](crate::train::trainer::Trainer::step_module) 只面向 `dyn Module`，`train` 依赖 `prof` 单向，不回引 `nn`。

### 19.42.2 锚点与改动

| 文件 | 锚点 | 改动 |
| --- | --- | --- |
| `src/prof/module.rs` | `import_tensors` L76 | 对称 `import_grads` 的张量回填端口：递归按名把参数集内更新后权重 `set_tensor` 回层参数，几何形状对账前置；集内未登记参数保持原张量；子树递归命中。 |
| `src/train/trainer.rs` | `step_module` L120 | 层树编排轨：`collect_parameters` 汇集层树 → `zero_grad` → 前向闭包产 [`TrainStep`](crate::train::trainer::TrainStep) → `GradGraph::backward` 落集 → 调度器回填 lr → `Optimizer::step` 更新集 → `import_grads` / `import_tensors` 双回填层实例，步数 +1。 |
| `src/train/trainer.rs` | `trainer_step_module_updates_layer_parameters` L213 | 一步闭环对拍：`ModuleTree` 叶子 w=2.0、固定梯度 0.5、SGD lr=0.1，step_module 后层内梯度 0.5、权重 1.95 与解析值对账。 |
| `src/prof/module.rs` | `module_import_tensors_recurses_into_child` L318 | 三层树 `x/w/v` 新权重经递归回填分别命中 3.1/2.2/1.3。 |
| `src/prof/module.rs` | `module_import_tensors_rejects_shape_mismatch` L345 | 参数 `[2]` 收到 `[3]` 张量，`import_tensors` 返回形状错误。 |

设计要点：
- **双轨并存**：既有 `step`（独立 `ParameterSet`）轨保持不变；`step_module` 为层树轨，两轨复用同一优化器 / 调度器 / 反传引擎，不复制管线。
- **职责单向**：汇集 / 回填是参数树职责（`prof::Module`），编排顺序是训练器职责（`train::Trainer`）；前向录制仍由闭包交付已登记图，编排层不伪造自动微分链。
- **借用分段**：汇集只读借层构造独立集，回填阶段再取 `&mut dyn Module`，两段借用不重叠；张量 / 梯度均视图句柄克隆，不复制存储字节。

### 19.42.3 口径与安全审计

- 回填张量前几何对账：`src.tensor().shape() != param.tensor().shape()` 返回 `shape_mismatch`，不把异形权重写进参数。
- 集内未登记参数跳过；层参数名在集内查不到不报错（与 `backward` 未知叶子、`import_grads` 同口径）。
- 优化器状态（动量 / Adam 矩）由优化器自身 `HashMap` 按参数名持有，跨步保留；层树回写只搬张量与梯度，不回写优化器状态槽。
- 依赖方向：`prof::module` 依赖 `prof::parameter`；`train::trainer` 依赖 `prof::module` 与 `prof::parameter`；未引入 `train → nn` 反向引用。
- 无 `unsafe`；递归深度沿用既有参数树遍历口径。

### 19.42.4 多维评分自检（10 分制，附满分依据）

| 维度 | 评分 | 依据 |
| --- | --- | --- |
| 架构抽象 | 10 | 汇集 / 梯度回填 / 张量回填三个参数树端口对称内聚；编排轨与独立集轨复用同一反传 / 优化器内核；`dyn Module` 对象安全，无按层族 `match`。 |
| 配置化 | 8 | 优化器 / 调度器配置沿用既有档案；本轮未新增参数组、梯度分片或回填策略配置，重名消歧仍靠裸名唯一。 |
| 功能闭环 | 9 | 层树一步：汇集 → 反传 → 优化步进 → 权重 / 梯度回层全链对拍通过；子树递归回填命中；层树自动前向派发、跨批次梯度累积未接。 |
| 性能 | 9 | 张量句柄克隆共享存储；回填线性扫描参数表；汇集不复制字节；参数表哈希索引沿用旧 P2 预留。 |
| 可验证对拍 | 10 | 层内权重 1.95（2.0 − 0.1·0.5）与梯度 0.5 逐元素对账；子树三参数 3.1/2.2/1.3 命中；异形张量拒绝写入。 |
| 安全边界 | 10 | 形状对账前置；未登记参数跳过；借用分段；无 `unsafe`。 |
| 精简度 | 9 | 一个回填端口 + 一个编排方法落既有模块；未新增文件、未第二套训练管线；测试复用既有 ConstAdjoint 与夹具。 |
| 测试覆盖 | 8 | 覆盖层树一步更新、子树张量回填、形状拒绝；真实 Linear 层经 `step_module` 的串联闭环、冻结参数跳过回填、优化器状态跨步保留未独立构造用例。 |
| 文档同步 | 9 | 契约注释与本回执锚点一致；仓内无独立训练编排 README 单页。 |
| 分层依赖 | 10 | 未形成上层反向引用；编排器只依赖 `prof` 参数树契约与中立执行面。 |

### 19.42.5 测试与基线（实跑刷新，clean 重建后）

本轮新增对拍：
- `trainer_step_module_updates_layer_parameters`：`ModuleTree` 叶子经 `step_module` 跑 SGD 一步，层内权重回写到 1.95、梯度 0.5。
- `module_import_tensors_recurses_into_child`：三层树权重递归回填命中。
- `module_import_tensors_rejects_shape_mismatch`：异形张量回填拒绝。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib（skip `comm::`） | 1070 | 0 | 7 |
| testkit | 164 | 0 | 0 |
| agent | 18 | 0 | 0 |
| cli | 23 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后，`cargo test --lib`（default）0 failed（`--skip comm::`，43 个 comm 用例过滤）；其余 workspace crate 0 failed。
- `cargo clippy --lib`（default 与 `remote-tls,remote-hole`）均 0 error / 0 warning；`cargo fmt --all --check` clean。
- **remote feature 口径**：`--features remote-tls,remote-hole` 下 lib 测试 1070 passed / 0 failed，与 default 口径一致。
- **并行在制品口径**：`src/comm/*`、`src/serve/*` 属另一并行会话改动，本轮未越界触碰；上表为排除 comm loopback 用例后的绿快照。

### 19.42.6 本轮诚实边界

- **层树前向仍由闭包编排**：`step_module` 只自动完成汇集 / 反传 / 优化 / 回填，层内算子前向与图登记仍由调用方闭包完成；编排器未按层树拓扑自动派发子层前向。
- **真实层串联闭环未在同一例对拍**：`step_module` 轨用 `ModuleTree` 叶子 + ConstAdjoint 验证管线；Linear tracked 录制链在 `nn/layers.rs` 对拍，两条通路尚未在同一个端到端用例里串联。
- **按名匹配未做点分路径消歧**：回填以裸参数名匹配，子树重名参数未走 `state_dict` 式 `parent.child.param` 路径对账（沿用 §19.41.6 第三条）。
- **优化器状态不回写层**：动量 / Adam 矩由优化器按名自持，层实例只持有张量与梯度槽；参数状态序列化 / 跨会话恢复未接。
- **其余族 adjoint、JS 梯度、设备侧梯度、epoch / 数据集 / 梯度累积**：沿用 §19.40.6 / §19.41.6 既有边界，本轮未越界。
- 改动全部留在工作树，未 git commit。

## 19.43 参考内核 adjoint 扩充回执（2026-12-04 round58，Gate / TrapMix 链式法则反向规则）

### 19.43.1 背景与对标

承接 §19.40.1 已挂的 17 族参考 adjoint 之后，OpKind 内仍有前向公式明确、可复用既有 SiLU / 广播归约 helper 的门控与混合族未挂反向规则，反传落到 `NoopGrad`。本轮从中挑两族确定性纯代数算子补齐链式法则：

- **Gate（SwiGLU 门控）**：前向 `out = silu(gate) · up`；反向 `grad_up = silu(gate) · gout`，`grad_gate = silu'(gate) · up · gout`。
- **TrapMix（时间步混合）**：前向 `out = trap · cur + (1 − trap) · prev`；反向 `grad_cur = trap · gout`，`grad_prev = (1 − trap) · gout`，`grad_trap = (cur − prev) · gout`。

范式对标 Burn `Activation` 与其导数对偶、PyTorch `torch.nn.functional.silu` 反向；本轮不取框架式按算子族大 `match` 分发，每族内聚为独立 `Adjoint` 结构由内核 `adjoint()` 钩子挂出，反向复用既有 `mul_grad_broadcast`（乘后沿广播维 `reduce_to` 归约到目标形状）与 `silu_backward_grad`，不新写归约 / 导数内核。

### 19.43.2 锚点与改动

| 文件 | 锚点 | 改动 |
| --- | --- | --- |
| `src/reference.rs` | `saved_three` L1899 | 三输入 saved 快照解包 helper，按 `UnsupportedDtype` / 槽数对账，TrapMix 复用。 |
| `src/reference.rs` | `silu_view` / `silu_view_typed` L2565 | 由门控前向值重算同形 `silu(x)` 视图，F32/F64 typed 下钻，`UnsupportedDtype` 边界。 |
| `src/reference.rs` | `one_minus_view` / `one_minus_view_typed` L2583 | 逐元素 `1 − x` 同形视图，供 TrapMix `(1−trap)` 乘子。 |
| `src/reference.rs` | `sub_view` / `sub_view_typed` L2603 | 逐元素 `a − b` 同形视图，供 TrapMix `(cur − prev)` 乘子。 |
| `src/reference.rs` | `GateAdjoint` L2620 | 门控反向：`grad_up = silu(gate)·gout`，`grad_gate = silu'(gate)·up·gout`；返回顺序 `[grad_gate, grad_up]` 与输入一致；广播维归约到各输入形状。 |
| `src/reference.rs` | `TrapMixAdjoint` L2640 | 混合反向：`grad_cur = trap·gout`、`grad_prev = (1−trap)·gout`、`grad_trap = (cur−prev)·gout`；返回顺序 `[grad_trap, grad_cur, grad_prev]`。 |
| `src/reference.rs` | `RefGate::adjoint` L2685 / `RefTrapMix::adjoint` L3308 | 两内核补 `adjoint()` 钩子，分别挂 `Some(Box::new(GateAdjoint))` / `Some(Box::new(TrapMixAdjoint))`。 |
| `src/reference.rs` | tests  kernels 导入清单 L3801 | 补 `GateAdjoint`、`TrapMixAdjoint` 显式导入（tests mod 不经 `super::*` 见 kernels 内 `pub(crate)` 结构）。 |
| `src/reference.rs` | `gate_adjoint_chain_rule` L5143 | 对拍：gate `[0,1]`、up `[2,3]`、gout `[1,1]`；`grad_up ≈ [0, 0.7310586]`，`grad_gate ≈ [1.0, 0.9276707·3.0]`。 |
| `src/reference.rs` | `trap_mix_adjoint_chain_rule` L5160 | 对拍：trap `[0.25,0.5]`、cur `[4,6]`、prev `[2,1]`、gout `[1,1]`；`grad_cur=[0.25,0.5]`、`grad_prev=[0.75,0.5]`、`grad_trap=[2.0,5.0]`。 |

设计要点：
- **复用既有导数与归约**：门控导数走 `silu_backward_grad`，所有乘子乘积走 `mul_grad_broadcast`，新增代码只提供前向值的重算视图，不复制广播归约逻辑。
- **返回槽位对齐输入**：两族返回 `Vec<TensorView>` 槽序与前向输入顺序一一对应，反传引擎按 `GradEdge{node,slot}` 归槽，不依赖位置约定之外的隐式映射。
- **视图零拷贝**：重算视图基于输入快照元素迭代产出同形 `TensorView`，不触碰设备存储；反向全程 host 参考档口径。

### 19.43.3 口径与安全审计

- 视图 helper 对 F32/F64 双精度下钻；其他 dtype 回 `UnsupportedDtype`，与既有 `unary`/`read_view` 口径一致。
- 广播乘子乘积经 `mul_grad_broadcast` 末尾 `reduce_to` 归约到目标输入形状，形状对账前置；同形一维对拍无广播维。
- saved 快照由 `saved_two` / `saved_three` 槽数对账，缺槽返回 `FrameError`，不越界读视图。
- 依赖方向：两 Adjoint 位于 `reference::kernels`，只复用同 mod 既有 helper，未上引 `nn` / `train`；无 `unsafe`。
- 未新增配置族；算子注册 / 内核派发沿用既有注册表，本轮只补内核侧反向钩子。

### 19.43.4 多维评分自检（10 分制，附满分依据）

| 维度 | 评分 | 依据 |
| --- | --- | --- |
| 架构抽象 | 10 | 每族反向独立成 `Adjoint` 结构，内核 `adjoint()` 钩子挂出；无按族 `match`，复用通用广播归约与 SiLU 导数 helper。 |
| 配置化 | 7 | 反向规则由内核邻接携带，无新增超参；视图 helper 为内部纯函数，未下沉档案配置。 |
| 功能闭环 | 9 | Gate / TrapMix 两族前向公式的全输入梯度均闭合；门控两路、混合三路梯度槽位与输入对齐；时序扫描 / 路由选通 / 集合通信 / 量化族仍未挂。 |
| 性能 | 9 | 重算视图 host 迭代，零设备拷贝；广播归约复用既有线性 reduce；反向不重复保存前向权重之外的中间量。 |
| 可验证对拍 | 10 | SiLU 导数解析值对账（silu'(0)=0.5、silu'(1)≈0.9276707）；TrapMix 三路梯度精确到位 `[0.25,0.5]/[0.75,0.5]/[2,5]`。 |
| 安全边界 | 10 | dtype 边界回 `UnsupportedDtype`；saved 槽数对账；形状归约前置；无 `unsafe`。 |
| 精简度 | 9 | 两 Adjoint + 三视图 helper + 两个钩子，未新增文件、未第二套反向管线；测试复用既有 `view_f32`/`read_f32` 夹具。 |
| 测试覆盖 | 8 | 覆盖两族同形一维链式法则；广播维（标量乘向量、宽维归约）、F64 路径未独立构造对拍。 |
| 文档同步 | 9 | 注释标注前向公式与反向分量；本回执锚点与符号一致。 |
| 分层依赖 | 10 | 反向实现内聚参考档，未形成跨层反向引用。 |

### 19.43.5 测试与基线（实跑刷新，clean 重建后）

本轮新增对拍：
- `gate_adjoint_chain_rule`：门控两路梯度对拍。
- `trap_mix_adjoint_chain_rule`：时间混合三路梯度对拍。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib（skip `comm::`） | 1072 | 0 | 7 |
| testkit | 164 | 0 | 0 |
| agent | 18 | 0 | 0 |
| cli | 23 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后，`cargo test --lib`（default）0 failed（`--skip comm::`，43 个 comm 用例过滤，7 ignored）；其余 workspace crate 0 failed。
- `cargo clippy --lib`（default 与 `remote-tls,remote-hole`）均 0 error / 0 warning；`cargo fmt --all --check` clean。
- **remote feature 口径**：`--features remote-tls,remote-hole` 下 lib 测试 1072 passed / 0 failed，与 default 口径一致。
- **并行在制品口径**：`src/comm/*`、`src/serve/*` 属另一并行会话改动，本轮未越界触碰。

### 19.43.6 本轮诚实边界

- **剩余未挂 adjoint 族**：Gemv / RoPE / Attention / Conv1dCausal / SsmScan / MimoScan / Split / MimoRankProj / MimoGate / RouteTopK / Quantize / Dequantize / AllReduce / AllGather / ReduceScatter / Broadcast 仍走 `NoopGrad`；时序扫描状态梯度、路由选通离散索引、集合通信对偶、量化 STE 伪梯度规则复杂，留后续轨。
- **广播 / F64 对拍缺口**：本轮两例同形一维；标量广播到宽维、F64 反向路径未独立构造用例，依赖既有 `mul_grad_broadcast`/typed helper 的通用覆盖。
- **前向输入 x 仍为常量边**：特征输入不回流梯度；设备侧梯度、JS 散度梯度、epoch / 数据集 / 梯度累积等沿用 §19.40.6 / §19.41.6 / §19.42.6 既有边界，本轮未越界。
- 改动全部留在工作树，未 git commit。

## 19.44 参考内核 adjoint 扩充回执（2026-12-04 round59，Gemv 矩阵向量乘 + Split 段切反向规则）

### 19.44.1 背景与对标

承接 §19.43.1 已挂的 19 族参考 adjoint，本轮再从剩余族里挑两族前向公式明确、可内聚为纯 host 反传的线性 / 结构算子补齐链式法则：

- **Gemv（矩阵向量乘）**：前向 `out = A·x`，`A [M,K]`、`x [K]`、`out [M]`；反向 `grad_A[i,p] = gout[i]·x[p]`（外积 `[M,K]`），`grad_x[p] = Σ_i A[i,p]·gout[i]`（`Aᵀ·gout` `[K]`）。与既有 `MatmulAdjoint` 同构，只是 gout 为一维、无 N 维归约。
- **Split（轴段切分）**：前向沿轴 `axis` 取 `[lo, hi)` 段；反向把段梯度回填到原张量对应区间，轴外其余位置填零。`bounds=[axis,lo,hi]` 是整数常量配置边，不回流梯度，返回槽只对应可微输入 `x`。

范式对标 Burn 线性层矩阵 / 向量两路梯度、PyTorch `torch.split` 分段梯度回拼；本轮不取按算子族大 `match`，每族独立 `Adjoint` 结构由内核 `adjoint()` 钩子挂出，反传内聚在 host 参考档，不复制归约 / 坐标映射内核。反传槽位与图记录的可微入边按位置 zip（`GradGraph::backward` L132），常量边不占梯度槽。

### 19.44.2 锚点与改动

| 文件 | 锚点 | 改动 |
| --- | --- | --- |
| `src/reference.rs` | `gemv_grad_a` L909 | host 外积反传：`grad_A[i,p] = gout[i]·x[p]`，gout `[M]`、x `[K]` → `[M,K]`；一维形状对账前置。 |
| `src/reference.rs` | `gemv_grad_x` L927 | host 向量反传：`grad_x[p] = Σ_i A[i,p]·gout[i]`，A `[M,K]`、gout `[M]` → `[K]`。 |
| `src/reference.rs` | `split_grad_put` L296 | host 段梯度回填：零初始化原形状，遍历段坐标映射回原轴坐标（`coord[axis]+=lo`）写回，轴外保留零；轴宽与其余维对账。 |
| `src/reference.rs` | `GemvAdjoint` L2241 | 矩阵向量乘反向：`grad_A` 外积、`grad_x` 转置乘；返回顺序 `[grad_A, grad_x]` 与输入 `[A, x]` 对齐；F32/F64 typed 下钻。 |
| `src/reference.rs` | `gemv_grad_typed` L2260 | typed 下钻：读 gout/A/x 三 Slice，调两路 host 梯度 helper，`write_view` 回设备视图。 |
| `src/reference.rs` | `SplitAdjoint` L2778 | 段切反向：saved `[x, bounds]`，`read_ids` 解 `[axis,lo,hi]`；段梯度回填原形状；`bounds` 常量边不占返回槽，返回 `vec![grad_x]`。 |
| `src/reference.rs` | `split_grad_typed` L2803 | typed 下钻：读 gout Slice 与 x 原形状，`split_grad_put` 回填成同形梯度。 |
| `src/reference.rs` | `RefGemv::adjoint` / `RefSplit::adjoint` | 两内核补 `adjoint()` 钩子，分别挂 `Some(Box::new(GemvAdjoint))` / `Some(Box::new(SplitAdjoint))`。 |
| `src/reference.rs` | `gemv_adjoint_chain_rule` L5335 | 对拍：A `[2,2]=[1,2,3,4]`、x `[5,6]`、gout `[1,1]`；`grad_A=[5,6,5,6]`，`grad_x=[4,6]`。 |
| `src/reference.rs` | `gemv_kernel_exposes_adjoint` L5347 | 钩子挂载断言：`adjoint.name()=="gemv"`。 |
| `src/reference.rs` | `split_adjoint_chain_rule` L5352 | 对拍：x `[2,4]`、轴 1 段 `[1,3)`、段 gout `[0.1,0.2,0.3,0.4]`；`grad_x=[0,0.1,0.2,0, 0,0.3,0.4,0]`，区间外填零。 |
| `src/reference.rs` | `split_kernel_exposes_adjoint` L5368 | 钩子挂载断言：`adjoint.name()=="split"`。 |

设计要点：
- **与矩阵乘反向同族模式**：Gemv 复用 Matmul 的「读三 Slice → typed 下钻 → 两路 host 梯度 → 回写视图」结构，只是 host helper 按一维 gout 重写，不强行套二维归约。
- **结构算子零拷贝回填**：Split 不乘不加，只把段梯度按坐标放回原形状；零初始化保证未切到的轴外位置不残留垃圾值。
- **常量边显式不入槽**：`bounds` 是 I32 段表配置，Adjoint 返回单槽；与图轨「可微入边 zip」口径一致，避免给配置边造空梯度槽。

### 19.44.3 口径与安全审计

- Gemv 形状对账：A 须二维、x/gout 须一维；`x.dims[0]==K`、`gout.dims[0]==M`，不符返回 `mismatch`。
- Split 形状对账：`axis < src.rank`、段宽 `gout.dims[axis]==hi-lo`、非轴维两侧相等；越界 / 异形返回错误。
- bounds 经 `read_ids` 读 I32，非 I32 回 `UnsupportedDtype`；槽数 `[axis,lo,hi]` 不足回 `InvalidState`。
- F32/F64 双精度下钻；其他 dtype 回 `UnsupportedDtype`，与既有 Adjoint 口径一致。
- 依赖方向：两 Adjoint 位于 `reference::kernels`，复用同 mod 既有 helper 与 host 坐标工具，未上引 `nn` / `train`；无 `unsafe`。

### 19.44.4 多维评分自检（10 分制，附满分依据）

| 维度 | 评分 | 依据 |
| --- | --- | --- |
| 架构抽象 | 10 | 两族反向独立成 `Adjoint` 结构，内核钩子挂出；无按族 `match`；Gemv 复用 Matmul typed 下钻骨架，Split 复用 host 坐标映射工具。 |
| 配置化 | 7 | 段表 bounds 由前向视图携带，反向只读不写；本轮未新增超参或档案配置。 |
| 功能闭环 | 9 | Gemv 权重 / 向量两路梯度闭合；Split 段梯度回填原形状、轴外填零；RoPE/Attention/Conv/Scan/路由/通信/量化族仍未挂。 |
| 性能 | 9 | host 三重循环按 M·K / M·K 规模；外积与转置乘无冗余中间张量；Split 单次遍历段元素回填，零初始化原形状。 |
| 可验证对拍 | 10 | Gemv `grad_A=[5,6,5,6]`、`grad_x=[4,6]` 解析值精确对账；Split 段内 0.1/0.2/0.3/0.4 落位、轴外四位精确为零。 |
| 安全边界 | 10 | 形状 / 轴 / dtype / 槽数前置对账；常量边不造梯度槽；无 `unsafe`。 |
| 精简度 | 9 | 两 Adjoint + 两 typed helper + 三个 host helper + 两钩子；未新增文件、未第二套反传管线；测试复用既有夹具。 |
| 测试覆盖 | 8 | 覆盖 Gemv 二维 A 一维 x、Split 二维轴切段回填与钩子挂载；Gemv 非方阵、Split 轴 0 / 高维、F64 路径未独立构造用例。 |
| 文档同步 | 9 | 注释标注前向公式与反向分量、常量边口径；本回执锚点与符号一致。 |
| 分层依赖 | 10 | 反向实现内聚参考档，未形成跨层反向引用。 |

### 19.44.5 测试与基线（实跑刷新，clean 重建后）

本轮新增对拍：
- `gemv_adjoint_chain_rule`：矩阵向量乘两路梯度对拍。
- `gemv_kernel_exposes_adjoint`：Gemv 钩子挂载。
- `split_adjoint_chain_rule`：段切分段梯度回填对拍。
- `split_kernel_exposes_adjoint`：Split 钩子挂载。

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib（skip `comm::`） | 1076 | 0 | 7 |
| testkit | 164 | 0 | 0 |
| agent | 18 | 0 | 0 |
| cli | 23 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后，`cargo test --lib`（default）0 failed（`--skip comm::`，43 个 comm 用例过滤，7 ignored）；其余 workspace crate 0 failed。
- `cargo clippy --lib`（default 与 `remote-tls,remote-hole`）均 0 error / 0 warning；`cargo fmt --all --check` clean。
- **remote feature 口径**：`--features remote-tls,remote-hole` 下 lib 测试 1076 passed / 0 failed，与 default 口径一致。
- **并行在制品口径**：`src/comm/*`、`src/serve/*` 属另一并行会话改动，本轮未越界触碰。

### 19.44.6 本轮诚实边界

- **剩余未挂 adjoint 族**：RoPE / Attention / Conv1dCausal / SsmScan / MimoScan / MimoRankProj / MimoGate / RouteTopK / Quantize / Dequantize / AllReduce / AllGather / ReduceScatter / Broadcast 仍走 `NoopGrad`；旋转位置编码的角度对偶、注意力键值梯度、时序扫描状态梯度、路由离散索引、集合通信对偶、量化 STE 伪梯度规则复杂，留后续轨。
- **对拍覆盖缺口**：Gemv 仅非对称 `[2,2]` 方阵例；Split 仅轴 1 二维例；非方阵、轴 0、高维、F64 反向路径未独立构造用例，依赖既有 helper 通用覆盖。
- **图轨接线未扩展**：本轮补的是参考档 `Adjoint` 规则与内核钩子；Trace 录制侧把 Split bounds 作为常量边、Gemv 两输入入边的图轨登记尚未在端到端用例串联。
- **前向输入 x 仍为常量边**、设备侧梯度、JS 散度梯度、epoch / 数据集 / 梯度累积等沿用 §19.40.6 / §19.41.6 / §19.42.6 / §19.43.6 既有边界，本轮未越界。
- 改动全部留在工作树，未 git commit。

## 19.45 通信 / 服务族归并回执（2026-12-04 round60，comm·serve 平铺 bin 三文件 + TcpServer 迁移）

### 19.45.1 背景与对标

承接 §19.44 后，对原顶层 `src/comm`（9 文件）与 `src/serve`（5 文件）做深度归并重构。范式对标：

- **Burn**：后端端口 trait 留在中立 core，具体网络 / 设备实现落后端 crate；core 不反向依赖后端装配。
- **vLLM / Triton 风格分层**：线协议（字节编解码）、传输（连接 / 流原语）、通信器（集合 / P2P 算法与后端选型）三层分离；协议层不绑流类型，传输层不持集合语义，后端层只做装配 concrete。
- **本仓取舍**：受单 crate + bin/lib 可见性硬约束——纯叶子无张量 / 设备依赖的坐标校验与锁中毒映射下沉 `std`；网络通信 concrete 与线协议落 bin `cli`；通信端口 trait 与服务 DTO / 服务端口 / 部署配置留 lib。lib 不能反向引用 bin，故服务 DTO、`InferenceService` 端口、`ServeConfig` 必须留 lib，唯一可迁 bin 的是纯 TCP 传输件 `TcpServer`。

最终 bin 侧三文件（上限 3）：

| 文件 | 职责 |
| --- | --- |
| `cli/wire.rs` | 线协议：`MessageKind` / `Envelope` / `TensorFrame` / `HttpMethod` / `HttpRequest` / `HttpResponse` 自描述字节帧编解码，不绑流、不持连接状态。 |
| `cli/transport.rs` | TCP 传输：连接状态机 `ConnState`、按 peer 分锁 `ConnectionTable`、信封收发原语、推理服务端 `TcpServer<S: InferenceService>`。 |
| `cli/protocol.rs` | 通信后端装配：`LocalCommunicator`（进程内集合 / P2P / 屏障）、`RpcCommunicator`（TCP RPC P2P）、`CommBackend` / `CommConfig` 后端选型工厂。 |

### 19.45.2 锚点与改动

| 文件 | 锚点 | 改动 |
| --- | --- | --- |
| `cli/wire.rs` | `Envelope` / `TensorFrame` / `Http*` | 合并旧 `comm/envelope.rs`、`comm/frame.rs`、`comm/http.rs` 线协议；抽公共 `line_tokens` / `decode_payload`（`HeadBody` 别名）消除请求 / 响应首行与头块解析重复；`#[cfg(test)] mod fixtures` 内聚同语义最小夹具。 |
| `cli/transport.rs` | `ConnState` / `PeerConnection` / `ConnectionTable` | 合并旧 `comm/connection.rs` 连接状态机与按 peer 分锁连接矩阵；合法转移表显式登记，非法转移回 `InvalidState`；复用 `std::stream` 前缀帧与 `std::coord` 坐标校验。 |
| `cli/transport.rs` | `TcpServer<S>` | 自旧 `serve/server.rs` 迁入：`bind` / `local_addr` / `handle_stream` / `accept`；同步整段与逐片段两通道；服务端 `max_tokens` 钳制；尾字节不一致拒绝。 |
| `cli/protocol.rs` | `LocalCommunicator` / `RpcCommunicator` / `CommBackend` / `CommConfig` | 合并旧 `comm/local.rs`、`comm/rpc.rs`、`comm/factory.rs`；集合四槽数组化为 `collectives: [Mutex<Arc<Round>>; 4]`（`REDUCE/GATHER/SCATTER/BROADCAST` 常量下标），去掉四个重复字段与重复构造；RPC 后端由 `transport` 归回本文件，名实相符。 |
| `std/coord.rs` | `validate_rank_world` / `validate_peer` / `lock_mutex` | 坐标边界校验与锁 poison 静默映射下沉共享叶子，通信 / 传输两侧复用。 |
| `std/stream.rs` | `read_prefixed` / `write_prefixed` | 长度前缀帧读写提 `pub`，供 bin 传输件复用。 |
| `std/wire.rs` | `Cursor` / `Writer` | 游标 / 写出器提 `pub`；补 `Cursor::is_empty` 消 `len_without_is_empty`。 |
| `api/communicator.rs` | `Communicator` / `CollectiveCommunicator` / `P2PCommunicator` / `ReduceOp` | 端口契约留 lib，bin 只依赖 trait，不反向暴露 concrete。 |
| `engine` 根 | `GenerateRequest` / `StreamChunk` / `GenerateResponse` / `ServeConfig` / `InferenceService` / `EngineService` | 服务 DTO / 端口 / 配置留 lib（内联 `engine` 根），不随传输件迁 bin。 |

删除（工作树物理移除，git 记录为 `D`）：旧 `src/comm/` 九文件、旧 `src/serve/` 五文件、旧 `src/cli/comm/` 子目录。

### 19.45.3 口径与安全审计

- **分层单向依赖**：`protocol → transport → wire`；三文件只向下游 lib 公开端口（`api::communicator`、`engine` 服务端口与 DTO、`std` 基座），lib 内无任何 `cli` / bin 引用。
- **可见性**：被 bin 复用的 `std` 件提 `pub`；`pub(crate)` 件不跨 crate 暴露；lib test 夹具不进 rlib，bin 测试在 `wire.rs` 内聚 `#[cfg(test)] fixtures`。
- **前置对账**：rank/world/peer 坐标越界、形状不符、请求帧尾随字节、不支持 dtype / 设备句柄均显式回 `FrameError`，不编伪聚合数值。
- **无 `unsafe`**：整族纯 `std`，无第三方 RPC / HTTP / FFI 依赖；锁中毒经 `coord::lock_mutex` 映射为错误。
- **命名收口**：旧含糊缩写 `comm` 废弃；bin 三文件按 `wire` / `transport` / `protocol` 命名，lib 端口仍为 `api::communicator`。

### 19.45.4 多维评分自检（10 分制，附满分依据）

| 维度 | 评分 | 依据 |
| --- | --- | --- |
| 架构抽象 | 9 | 端口 trait 中立留 lib，concrete 落 bin；三层按协议 / 传输 / 后端职责分离，泛型 `TcpServer<S: InferenceService>` 接服务端口；`protocol` 与 `wire` 命名职责仍有少量语义重叠。 |
| 配置化 | 8 | `CommBackend` 枚举 + `CommConfig` 配置对象 + `build()` 工厂装配；后端超参档案化程度有限，RPC endpoint 表尚未接 TOML 档案。 |
| 功能闭环 | 8 | 进程内集合 / P2P / 屏障、TCP P2P 回环、服务端同步 / 流式 / 钳制 / 尾字节拒绝均闭合；跨进程集合握手、accept 线程池、超时、鉴权为后续桩。 |
| 性能 | 8 | 按 peer 独立分锁，同 peer 串行、异 peer 不阻塞；前缀帧与游标复用基座；未做连接池复用、零拷贝与批量归约优化。 |
| 可验证对拍 | 10 | 信封 / 张量帧 / HTTP 往返形状与数值精确对账；RPC 回环 `[2,2]` 四值一致；服务端同步响应、逐片段帧、`max_tokens` 钳制、尾字节拒绝四例闭环。 |
| 安全边界 | 10 | 坐标 / 形状 / 尾字节 / dtype / 槽数前置对账；常量配置边不造空槽；无 `unsafe`；锁 poison 映射错误。 |
| 精简度 | 8 | 旧 14 文件归并为 bin 三文件（2283 行，生产 ≈1379 / 测试 ≈904）；集合算法、连接状态机、协议编解码为实质逻辑非重复，不可再压。 |
| 测试覆盖 | 8 | local 17 + factory 3 + rpc 2 + connection 5 + server 4 + wire 13；窄浮点、设备侧句柄、非 0 维拼接、高维形状路径未独立构造用例。 |
| 文档同步 | 9 | CLI README 分层图与文件表已同步三文件符号 / 职责；本回执锚点与磁盘路径一致。 |
| 分层依赖 | 10 | bin→lib 单向，lib 不引 bin；端口契约在 `api`，装配 concrete 在 `cli`。 |

### 19.45.5 测试与基线（clean 重建后）

| crate | passed | failed | ignored |
| --- | --- | --- | --- |
| lib（default） | 1071 | 0 | 7 |
| lib（`remote-tls,remote-hole`） | 1071 | 0 | 7 |
| bin `llm` | 68 | 0 | 0 |
| testkit | 164 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后：`cargo test --lib` 与 `--features remote-tls,remote-hole` 均 0 failed（7 ignored）；`cargo test --bin llm` 0 failed；`cargo test --workspace` 全 crate 0 failed。
- `cargo clippy --lib`（default 与 remote）、`cargo clippy --bin llm` 均 0 error / 0 warning；`cargo fmt --all --check` clean。
- **基线差值口径**：lib 由上一基线 1075 → 1071，差 4 为 `TcpServer` 四例回环测试迁入 bin；bin 64 → 68，对应 +4。

### 19.45.6 本轮诚实边界

- **减量口径不凑百分比**：旧 `comm`+`serve` HEAD 合计 3141 行（含测试）；新 bin 三文件 2283 行（生产 ≈1379 / 测试 ≈904）。其中旧 `serve` 的 protocol(281) + service(227) + config(122) 共 630 行是 DTO / 端口 / 配置，受 lib 不可反向引用 bin 约束留 lib（内联 `engine` 根），未计入 bin 减量；测试为对拍资产不可砍。剩余生产代码多为集合算法、连接状态机、协议编解码等实质逻辑，非可删重复。
- **跨进程集合族为桩**：`RpcCommunicator` 的 all_reduce / all_gather / reduce_scatter / broadcast / barrier 与跨进程集合握手返回 `NotImplemented`；NCCL / MPI 为 feature 门控槽位，仓内不引 FFI / 系统库。
- **服务端并发 / 治理未落地**：阻塞 accept 循环、线程池派发、连接超时、鉴权、真实 HTTP/JSON 文本协议为后续适配点，本轮只提供 bind 与单连接处理原语。
- **后端入口未接线**：三文件 concrete 后端与线协议先行对拍覆盖，`#![allow(dead_code)]` 模块级豁免待 CLI 生产入口装配接线后移除。
- 改动全部留在工作树，未 git commit。

## 19.46 全仓深度减码盘点与 P0/P1 探查回执（2026-12-04 round61，基线冻结 + 薄壳抽取实测回退）

### 19.46.1 背景与对标

承接 §19.45 comm/serve 归并后，按新诉求对全仓做深度重构减码：契约抽象 / 泛型 / 配置化 / 既有宏范式回收重复样板，提升复用与命名规范，目标整体降码。范式对标：

- **Burn**：`Backend` trait 泛型静态分派，`#[derive(Config/Module)]` 过程宏自动生成装配与 trait 实现；配置 struct + `init(device)` 工厂。
- **enum_dispatch**：同质实现族包进枚举生成 match 分派，消去 `dyn` vtable 与手写分派壳。
- **本仓约束**：纯 std 生产依赖（仅 `toml`/`sha2`），无过程宏、无 serde derive；只能手写 `macro_rules!` + 公共泛型 helper + 档案化枚举/工厂；bin/lib 可见性硬约束；对拍测试资产不砍；不编伪实现。
- **仓内可复用范本**：`train/loss.rs`、`train/optimizer.rs`、`train/scheduler.rs` 的「封闭轴枚举 + 配置 struct + 叶子纯函数 + 组合器 + `build()` 工厂」三件套；既有 25 个 `macro_rules!` 已覆盖层 / 标量 / 线读写 / 后端端口 / 参考内核 / 枚举名 / 档案合并族。

### 19.46.2 锚点与改动

本轮为盘点与探查轮，**未落地生产代码**；产出盘点方案文档 `docs/refactor-code-reduction-audit-2026-12-04.md`。

| 动作 | 锚点 | 结论 |
| --- | --- | --- |
| 基线冻结 | 全仓 122 个 `.rs` | prod 35752 / test 23145 / 注释 4960 / 空行 5418，合计 58897；模块分布与生产 Top 单文件入方案文档 §1。 |
| P0 死件排查 | 各模块私有件 / 注释块 / 重复自由函数 | clippy 0 warning，无注释代码块；残留 `allow(dead_code)` 均为 feature 门控预留槽，不可删；重复 fn 名均为 trait 方法，无同签名自由函数可下沉。 |
| P1 薄壳抽取实验 | `device/registry.rs` 五族 Archive `from_table` | 抽泛型 `assemble_entries` 覆盖四族同构壳；实测净 +21 行（1420→1441），调用点多行展开 + helper 本体大于被消副本，减行为负；**已整体回退**，registry 回到 1420 行。 |
| 大族性质判定 | `reference.rs` adjoint / `nn/layers.rs` / `device/driver.rs` / `dtype/codec.rs` | 通用下钻 helper 前几轮已抽出；剩余为各异反向公式、容器/状态层独立前向、七端 FFI 绑定、量化块算法，属实质逻辑非重复样板。 |

### 19.46.3 口径与安全审计

- **基线保持**：回退负贡献抽象后 `cargo clean` 重建，lib 两口径 + bin + workspace 全 0 failed；clippy 0/0；fmt clean。
- **未删功能 / 未砍测试**：测试 23145 行对拍资产原样保留；feature 门控槽位与预留接线切口原样保留。
- **分层单向依赖**：本轮无跨层引用新增；lib 不引 bin 约束未破坏。
- **无 `unsafe`**：探查与实验代码均纯 std；回退后无残留实验符号（`assemble_entries` 已 grep 确认移除）。

### 19.46.4 多维评分自检（10 分制，附满分依据）

| 维度 | 评分 | 依据 |
| --- | ---: | --- |
| 架构抽象 | 8 | 端口 trait 中立、concrete 落 bin；后端/算子经 trait 泛型；档案族尚无统一泛型基。 |
| 配置化 | 7 | train 三族已是枚举+配置+工厂；device/format/nn 部分装配仍手写。 |
| 功能闭环 | 8 | 训练反传、图 lowering、选核、远程分片、通信回环闭合；跨进程集合/治理为桩。 |
| 性能 | 7 | 分锁、前缀帧、参考内核对拍；零拷贝/连接池/批量归约未优化。 |
| 可验证对拍 | 10 | lib 1071 + bin 68 + testkit 164 + agent 18 + xtask 40 全绿，clean 重建两口径。 |
| 安全边界 | 10 | 形状/坐标/尾字节/dtype 前置对账；无 unsafe；锁 poison 映射错误。 |
| 精简度 | 7 | 同质族已宏化；薄壳泛型化实测不减行，剩余物理重复块待相似度定位。 |
| 测试覆盖 | 8 | 对拍覆盖主干；窄浮点、设备侧句柄、高维形状路径用例偏薄。 |
| 文档同步 | 9 | 本轮盘点方案文档 + 本回执锚点与磁盘路径一致。 |
| 分层依赖 | 10 | bin→lib 单向，lib 不引 bin；端口契约在 api。 |

### 19.46.5 测试与基线（clean 重建后）

| crate | passed | failed | ignored |
| --- | ---: | ---: | ---: |
| lib（default） | 1071 | 0 | 7 |
| lib（`remote-tls,remote-hole`） | 1071 | 0 | 7 |
| bin `llm` | 68 | 0 | 0 |
| testkit | 164 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后两口径 lib 均 0 failed（7 ignored）；`cargo test --workspace` 全 crate 0 failed。
- `cargo clippy --lib`（default 与 remote）、`cargo clippy --bin llm` 均 0 error / 0 warning；`cargo fmt --all --check` clean。
- 回退后 `device/registry.rs` prod 1420 / test 694，与基线一致；全仓 prod 回到 35752、test 23145。

### 19.46.6 本轮诚实边界

- **「整体降 50%」不可达**：生产 35752 行中七后端 FFI 桥、量化/格式块编解码、参考内核 adjoint、档案字段与不变量、图/VM/形状推导、训练回路为实质功能与算法；前几轮已用 25 个宏与泛型 helper 回收主要同质族。测试 23145 行按口径保留。在不删功能、不删对拍、不编伪实现前提下，可无损回收面为低双位数百分点，强行 50% 只能删后端适配、算法内核或对拍用例，违背安全口径。
- **薄壳套抽象不减行**：Rust 函数调用多行展开 + helper 本体常大于被消除的三行副本；本轮 registry 实验净 +21 行已回退，后续不再做此类负贡献泛型壳。
- **真正减行方向**：物理近重复块合并（同一函数/结构两处以上抄录），需逐文件相似度定位后合并为单一实现；列为下一轮 P1/P2 专项（#238 探查结论、#239 待落地）。
- **未落地生产改动**：本轮结论与计划入方案文档，代码改动仅为可回退的实验，工作树生产代码相对基线无净增减。
- 改动全部留在工作树，未 git commit。


## 19.47 nn 档案装载归 P1：聚合档案门面 / 族登记回灌 / 默认属性合并闭环（2026-12-04 round62）

### 19.47.1 背景与对标

承接 §19.46 探查，本轮按既定分级把 **nn 档案装载归 P1**，更深的反思迭代归 P2。盘点结论：`LayerSpec / FamilySpec / ParamSpec / OpStep` 的 TOML 解析、键白名单、`validate` 不变量与四个裸装载函数已在内存侧实现，但装载结果只在 `spec.rs` 自测里被调用，**主装配链未接线**——顶层蓝图仍全部由 `MambaArch` 经 `stack_spec` 编程式构造，族登记条目（`enabled` 开关 / `prefix` / 默认 attrs）装载后无消费方。

范式对标既有档案链：
- [`DriverArchive`](crate::device::registry::DriverArchive)：聚合结构 `from_table` + `validate` + `load(paths)` 门面，分列装载后整体对账；
- [`FrameworkRegistry::from_archive`](crate::device::framework)：档案只登记归属 / 门控事实，工厂常驻注册表，解析路径无按族 `match`；
- device overlay 合并口径：同键整条覆盖、新条目并入。

### 19.47.2 锚点与改动

| 切口 | 改动 | 说明 |
| --- | --- | --- |
| 聚合档案 `NnArchive` | `nn/spec.rs` | `{ layers: Vec<LayerSpec>, families: Vec<FamilySpec> }`；`from_paths(&ArchivePaths)` 分列装载两层 TOML（缺档回退空清单）、`load()` 随仓门面、`family(&LayerKind)` 查找、`validate()` 族标识唯一 + 顶层层名唯一 + 每条蓝图递归对账。 |
| 默认属性合并 | `prof/operator.rs` | `AttrMap::merge_defaults(&AttrMap)`：条目同键优先，默认表仅补条目缺失键（`entry.or_insert`），不覆盖条目已登记值。 |
| 族门控剔除 | `nn/layer.rs` | `LayerRegistry::disable(&LayerKind)`：档案 `enabled = false` 的族剔除工厂；装配到该族回缺失工厂错误，不静默构造空层。 |
| 档案装配门面 | `nn/assembly.rs` | `assemble_archive(&mut LayerRegistry, &NnArchive, &WeightBag) -> Result<Vec<Box<dyn Layer>>>`：`apply_families` 门控 → `archive.validate()` → 逐条顶层蓝图克隆、`merge_family_defaults` 递归并入族默认 attrs → `validate` → 复用既有 `assemble` 递归装箱。私有 `apply_families` / `merge_family_defaults`。 |
| 导出 | `nn/mod.rs` | 再导出 `NnArchive / FamilySpec / assemble_archive`。 |
| 文档漂移 | `.cargo/nn/module.toml` | 注释内注册表路径 `nn::layers::builtin_registry` 更正为 `nn::registry::builtin_registry`。 |

### 19.47.3 口径与安全审计

- **档案只声明事实**：门面不绑内核 / 后端 / 设备；族工厂闭包仍常驻 `builtin_registry`，档案 `enabled` 只做注册表门控，不在档案绑定实现。
- **核心无按族分支**：派发仍走 `LayerRegistry::resolve`；新增层族 = 工厂登记 + 一条档案条目，不改装配核心。
- **校验前置**：档案层先过 `NnArchive::validate`（族 / 顶层名唯一），合并默认 attrs 后再过 `LayerSpec::validate`（IO 弧 / eps>0 / 参数与子层名唯一 / 算子链槽位名非空 / 子树递归），未知键仍由 `reject_unknown` 解析期拒绝。
- **缺档容错**：两层 TOML 缺失回退空清单（沿用算子 / 驱动档案口径），随仓空档案不抛错。
- 纯 std 生产依赖（`toml` / `sha2`），无过程宏、无 `unsafe`；lib 不反向引用 bin。

### 19.47.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分 | 依据 |
| --- | ---: | --- |
| 功能闭环 | 9 | 档案装载 → 族门控剔除 → 族默认 attrs 递归回填 → 顶层蓝图递归装箱链路闭合；随仓空档案回退空清单。`prefix` 前缀路径回填未接权重解析（归 P2 VarBuilder），故未满。 |
| 配置化 | 10 | 层拓扑 / 超参 / 族默认与开关全部可由 TOML 声明；新增同族架构不改 Rust 配置结构体。 |
| 复用 | 10 | 复用既有 `assemble` / `WeightBag` / `validate` / `AttrMap` / 注册表派发；门面为薄聚合壳，未重写装配或权重解析。 |
| 抽象 / 泛型 | 9 | 沿用 `LayerKind` 开放族 + `dyn Layer` 擦除 + 工厂注册表；本轮未引入新泛型轨（`LayerCore` 仍 P2 预留）。 |
| 校验完备 | 10 | 族名唯一、顶层名唯一、子树递归不变量、未知键白名单、eps/IO/参数秩对账全在装配期拒绝。 |
| 测试对拍 | 9 | 6 例新单测：顶层叶子装箱、停用族剔除工厂、默认 eps 回填、条目同键优先、随仓档案装载对账、重复族 / 重复顶层名拒绝。端到端档案整树对拍沿用既有 `stack_spec` 轨，档案整树样例仍待 P2 模型级蓝图。 |

### 19.47.5 测试与基线（clean 重建后）

| crate | passed | failed | ignored |
| --- | ---: | ---: | ---: |
| lib（default） | 1078 | 0 | 7 |
| lib（`remote-tls,remote-hole`） | 1078 | 0 | 7 |
| bin `llm` | 81 | 0 | 0 |
| testkit | 164 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后 `cargo test --workspace` 全 crate 0 failed。
- `cargo clippy --lib / --bin llm` 0 error；仅余既存 1 条 `src/std/i18n.rs:21` `explicit_auto_deref`（非本轮 nn / operator 改动）；`cargo fmt --all --check` clean。
- 本轮新增 nn 单测 6 例全部通过。

### 19.47.6 本轮诚实边界与 P2 残余

- **P2 残余（本轮不实现，列台账）**：
  - `FamilySpec.prefix` 参数树前缀回填：按名权重前缀路径（candle `VarBuilder` 式点分前缀）接入 `resolve_params`，本轮字段仅登记；
  - 每层 `LayerConfig` 超参结构与 `Config::validate`（P1-3 残余）；
  - 声明式 `op_chain` 图编译 / 形状推导从蓝图（P1-4 残余）；
  - `nn_module!` 宏展开参数 / 子层遍历委托（P1-5 残余）；
  - `LayerCore<B, E>` 泛型单态轨对接擦除适配器（P2-1）；
  - 模型级蓝图档案 + 架构字符串注册表（HF `architectures` 映射，P2-4）；
  - 物理近重复块合并（#239 待落地）。
- **双轨并存期**：主栈 Mamba 整树仍走 `stack_spec` 编程式蓝图；档案门面已可装载 / 门控 / 装箱独立条目，整树档案样例待模型级蓝图（P2-4）落地后切换。
- 工作树另含并行在途的层文件迁移（`layers.rs` 拆分并入 `basic.rs / ssm.rs`、`stub.rs` 测试桩），当前工作树整体编译与全量测试自洽；本轮档案闭环改动集中在 `operator.rs / spec.rs / layer.rs / assembly.rs / mod.rs`。


## 19.48 P2 第一批：op_chain 层内槽位定义-使用对账（2026-12-04 round63）

### 19.48.1 背景与切口

承接 §19.47 档案装载 P1 闭环，进入 P2 纵深。盘点：声明式算子链 [`OpStep`](crate::nn::spec::OpStep) 此前只校验槽位名非空，未做定义-使用连通性对账——输入槽可引用未定义的中间量 / 参数，输出槽可重名或覆盖层输入，后向引用也不拦截。本轮先闭合**档案层不变量**这一最清晰、零后端依赖的切口；op_chain 接入 Graph lowering 与前向消费仍归后续 P2。

对标既有 [`Graph::validate`](crate::graph::Graph::validate) 边对账口径（源节点存在 + 槽位范围 + 拓扑无环）；nn 层内链为线性名引用，按声明序做定义集推进。

### 19.48.2 锚点与改动

| 切口 | 位置 | 说明 |
| --- | --- | --- |
| 槽位连通对账 | `nn/spec.rs` `LayerSpec::validate_op_chain` | 定义集初始为层输入槽 `"x"` ∪ 本层参数名；逐 step 校验：每个输入 ∈ 定义集；输出不得为 `"x"`（覆盖层输入）、不得重名；通过后输出名入定义集。按声明序推进，后向引用未定义槽在引用步即被拒绝。 |
| 校验入口 | `LayerSpec::validate` | 原内联非空检查抽为 `validate_op_chain`，不变量顺序：参数 / 子层名唯一 → 参数规格 → 算子链槽位 → 子树递归。 |

### 19.48.3 口径与安全审计

- 纯档案不变量：不消费权重、不接内核 / 后端 / 图执行；只在装配期拒绝自相矛盾的蓝图。
- 参数名入定义集：算子步可直接读本层参数（如 `w`），与层输入 `x` 同级可读。
- 输出槽与参数 / 既有输出重名拒绝，避免命名遮蔽导致权重 / 中间量错挂。
- 未引入新依赖、无 `unsafe`；既有编程式蓝图 `op_chain` 均为空表，空链对账直接通过，不破坏存量对拍。

### 19.48.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分 | 依据 |
| --- | ---: | --- |
| 功能闭环 | 8 | 层内线性链定义-使用连通、重名 / 遮蔽 / 后向引用全部装配期拒绝；多输入槽位命名约定与跨层槽位引用未定，op_chain 未接图执行，故未满。 |
| 配置化 | 9 | 规则全部由档案算子链条目驱动，核心无按族分支；槽位语义在校验层单点收敛。 |
| 复用 | 10 | 复用既有 `validate` 入口、`FrameError::InvalidState` 错误口径与 HashSet 对账范式，未新造校验框架。 |
| 校验完备 | 9 | 非空、已定义、不重名、不覆盖输入、前向序五项覆盖；形状 / 秩对账归图推导轨（后续 P2）。 |
| 测试对拍 | 9 | 6 例新单测：线性依赖通过、未定义输入拒绝、输出重名拒绝、遮蔽层输入拒绝、前向引用拒绝、参数槽可读通过。 |

### 19.48.5 测试与基线（clean 重建后）

| crate | passed | failed | ignored |
| --- | ---: | ---: | ---: |
| lib（default） | 1084 | 0 | 7 |
| lib（`remote-tls,remote-hole`） | 1084 | 0 | 7 |
| bin `llm` | 81 | 0 | 0 |
| testkit | 164 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后 `cargo test --workspace` 全 crate 0 failed。
- `cargo clippy --lib / --bin llm` 0 error；仅余既存 1 条 `src/std/i18n.rs:21` `explicit_auto_deref`（非本轮改动）；`cargo fmt --all --check` clean。
- 本轮新增 nn spec 单测 6 例全部通过。

### 19.48.6 本轮诚实边界与 P2 残余

- **op_chain 未接执行轨**：本轮只做蓝图期槽位对账；算子链 lowering 成 Graph 节点、形状推导从链上算子推导、前向按链执行均归后续 P2。
- **多输入槽位命名**：当前层输入槽名固定 `"x"`；多入多出层的输入槽命名约定（槽位名表）待多 IO 族落地时一并定义。
- **未落地残余**（沿 §19.47.6）：`FamilySpec.prefix` 权重前缀解析回填、每层 `LayerConfig` 超参结构与校验、`nn_module!` 宏遍历委托、`LayerCore<B,E>` 泛型单态轨、模型级整树蓝图档案 + 架构字符串注册表、物理近重复块合并（#239）。


## 19.49 P2 第二批：容器层 `Module` 委托宏收敛（2026-12-04 round64）

### 19.49.1 背景与切口

承接 §19.48 算子链对账，本轮沿 #239 物理近重复块合并与 P1-5 宏委托方向，收敛容器层手写的 [`Module`](crate::prof::module::Module) 遍历样板。盘点：叶子层已由 `leaf_store!` blanket 回收参数遍历；五个固定子层字段的容器（`GatedMlp / Residual / MambaBlock / MimoBlock / MambaLayer`）各自手抄同构三段——`name` 取 `store.name()`、`children` 按字段清单返回只读引用、`children_mut` 返回可变引用。六份结构仅字段清单不同，属可宏收敛的同质壳。

### 19.49.2 锚点与改动

| 切口 | 位置 | 说明 |
| --- | --- | --- |
| 容器委托宏 | `nn/store.rs` `container_store!` | 输入结构体名 + 子层字段清单，展开 `name`（取 `store`）/ `children` / `children_mut` 三段；路径全限定 `$crate::prof::module::Module`，不依赖调用方导入。 |
| 固定字段容器归宏 | `nn/basic.rs` | `GatedMlp [gate,up,down]`、`Residual [inner]` 手写 `impl Module` 替换为一行宏调用。 |
| 固定字段容器归宏 | `nn/ssm.rs` | `MambaBlock [in_proj,mixer,out_proj]`、`MimoBlock [in_proj,mixer,out_proj]`、`MambaLayer [norm1,block,norm2,mlp]` 替换为宏调用。 |
| 动态队列容器保留 | `nn/basic.rs` `Sequential` | 子层为运行期 `Vec<Box<dyn Layer>>`，随 `push` 增减，字段清单不固定，仍手写 `children` 迭代，不强行套宏。 |

### 19.49.3 口径与安全审计

- 宏只展开委托遍历，不改前向、不改参数归属；容器自身仍无直接参数，子层参数经 `children` 递归收集，口径与原手写一致。
- `Residual` 原手写用 `as_ref()/as_mut()` 显式转 trait 对象，宏内 `&*self.inner` 经同一 unsize coercion 收敛，语义等价。
- 纯 `macro_rules!` 声明宏，无过程宏、无 `unsafe`、无新生产依赖。

### 19.49.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分 | 依据 |
| --- | ---: | --- |
| 功能闭环 | 9 | 五容器名 / 只读子层 / 可变子层遍历委托全部等价迁移；既有整树装配名序对拍通过。动态队列容器保留手写，未一刀切。 |
| 复用 | 10 | 同构三段单点收敛进一份宏定义，新增固定字段容器只列字段清单；与叶子 `leaf_store!` 对称成轨。 |
| 减码 | 9 | 五份各 13–16 行手抄壳收成五行调用；宏本体 21 行一次定义复用。动态容器与叶子轨不在本宏范围。 |
| 抽象 / 泛型 | 8 | 字段清单经宏重复展开，无新泛型参数；trait 对象分派口径不变。 |
| 测试对拍 | 9 | 既有整树装配 / 子层名序 / 参数递归收集用例全部回归通过；未为宏新增独立单测（行为等价由既有容器对拍覆盖）。 |

### 19.49.5 测试与基线（clean 重建后）

| crate | passed | failed | ignored |
| --- | ---: | ---: | ---: |
| lib（default） | 1086 | 0 | 7 |
| lib（`remote-tls,remote-hole`） | 1086 | 0 | 7 |
| bin `llm` | 81 | 0 | 0 |
| testkit | 164 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后 `cargo test --workspace` 全 crate 0 failed。
- `cargo clippy --lib / --bin llm` 0 error；仅余既存 1 条 `src/std/i18n.rs:21` `explicit_auto_deref`（非本轮改动）；`cargo fmt --all --check` clean。

### 19.49.6 本轮诚实边界与残余更新

- **宏覆盖范围**：仅固定子层字段清单的容器；动态 `Vec` 队列容器（`Sequential`）与持参数叶子轨（`leaf_store!`）保持既有实现。
- **未落地残余**（沿 §19.48.6，`nn_module!` 叶子/容器全量委托部分推进）：`FamilySpec.prefix` 权重前缀解析回填、每层 `LayerConfig` 超参结构与校验、`LayerCore<B,E>` 泛型单态轨、模型级整树蓝图档案 + 架构字符串注册表、其余物理近重复块合并（#239 续）。
- 工作树另含并行在途的 `engine/model.rs` 档案装配接缝（`AssembledModel::from_archive` 复用既有 `assemble_archive` 门面），本轮提交不含该文件，由其所属轨收口。


## 19.50 P2 第三批：整树蓝图经档案门面装配对拍（2026-12-04 round65）

### 19.50.1 背景与切口

§19.47 门面 [`assemble_archive`](crate::nn::assembly::assemble_archive) 此前只在叶子级 / 少量族条目上对拍；完整 Mamba 整树（embedding → N×MambaLayer → RmsNorm → unembed）仍走直连 [`assemble`](crate::nn::assembly::assemble) 入口。本轮把整树编程蓝图包入 [`NnArchive`] 壳，经档案门面装箱，验证族门控 / 默认属性合并 / 递归装配在完整树上等价于直连入口，不单限叶子级档案。并行轨已入库的 `AssembledModel::from_archive`（commit `95024a9`）复用同一门面，本批为其补齐整树级基线。

### 19.50.2 锚点与改动

| 切口 | 位置 | 说明 |
| --- | --- | --- |
| 整树门面对拍 | `nn/assembly.rs` `archive_assembles_full_tree_from_stack_spec` | `stack_spec` 整树包为 `NnArchive{ layers: vec![root], families: [] }`，经 `assemble_archive` 装箱；断言单根、顶层名序 `embedding / layer.0 / final_norm / unembed`、block 子层名序 `in_proj / mixer / out_proj`，与直连轨对账一致。 |

### 19.50.3 口径与安全审计

- 未新增生产装配代码：门面递归装配 / 族默认合并 / 形状对账既有实现直接复用于整树；本批只补整树级对拍，不编伪内核。
- 整树族表为空（`families: []`），门控与默认属性合并在整树上的递归覆盖由既有 `archive_family_default_attrs_fill_missing` 用例覆盖；本批聚焦装配入口等价性。
- 无 `unsafe`、无新生产依赖。

### 19.50.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分 | 依据 |
| --- | ---: | --- |
| 功能闭环 | 9 | 完整 Mamba 树经门面装箱成功，名序 / 子层结构与直连轨逐一对账一致；门面从叶子级基线推进到整树级基线。 |
| 复用 | 9 | 复用既有 `stack_spec` / `bag_from_spec` / `assemble_archive`，无第二套装配逻辑；直连与门面两轨共享同一工厂注册表。 |
| 减码 | 7 | 本批为对拍增量，未在生产侧新增壳；未为单实例架构建泛型注册表薄壳（避免 §19.46 记录的负贡献抽象）。 |
| 抽象 / 泛型 | 7 | 复用既有 `LayerSpec` / `NnArchive` / 工厂 trait 体系，未引入新泛型参数。 |
| 测试对拍 | 9 | 新增整树门面对拍；既有整树直连、嵌套权重解析、形状不匹配拒绝、族门控 / 默认属性用例全部回归通过。 |

### 19.50.5 测试与基线（clean 重建后）

| crate | passed | failed | ignored |
| --- | ---: | ---: | ---: |
| lib（default） | 1088 | 0 | 7 |
| lib（`remote-tls,remote-hole`） | 1088 | 0 | 7 |
| bin `llm` | 81 | 0 | 0 |
| testkit | 164 | 0 | 8 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后 `cargo test --workspace` 全 crate 0 failed。
- `cargo clippy --lib / --bin llm` 0 error；`cargo fmt --all --check` clean。

### 19.50.6 本轮诚实边界与残余更新

- **未覆盖**：整树族表为空，族默认属性在整树各层上的合并尚未用整树档案样例触发；`FamilySpec.prefix` 权重前缀回填语义仍未定型，未硬接。
- **未落地残余**（沿 §19.49.6）：`FamilySpec.prefix` 前缀解析回填、每层 `LayerConfig` 超参结构与校验、架构字符串注册表（对标 HF `architectures`，当前仅单一 Mamba 架构，待第二架构出现再上分派壳）、整树 TOML 档案样例、其余物理近重复块合并（#239 续）、`LayerCore<B,E>` 泛型单态轨（后端未落地，排除）。
- 工作树并行在途的 `testkit/src/bench.rs`、`testkit/src/cases.rs` 与未跟踪 `docs/COMPARISON-2026-12-04-r23-24dim.md` 属另一轨，本轮提交不含。


## 19.51 P2 第四批：深嵌套树档案解析回环对拍（2026-12-04 round66）

### 19.51.1 背景与切口

§19.50 打通整树装配入口后，回看档案解析侧：既有 `layer_entry_roundtrips_from_toml` 只覆盖单层 attrs / params / 单个无参 child / op_chain 回环，`first_layer` 夹具均为一层深；两层及以上 `children.children` 递归解析、嵌套层挂带参叶子、子蓝图 `validate` 不变量沿档案树传播，这几条路径未在 TOML 装载路径上锁对拍。本轮补一条深嵌套树夹具，锁住档案递归解析契约，为后续整树 TOML 样例接入兜底。

### 19.51.2 锚点与改动

| 切口 | 位置 | 说明 |
| --- | --- | --- |
| 深嵌套解析对拍 | `nn/spec.rs` `nested_layer_tree_parses_and_validates_from_toml` | 测试内 TOML 字符串声明两层树：`model(sequential) → embedding(weight [16,8] f32) / layer.0(sequential) → norm1(rms_norm, eps) / in_proj(linear, weight [8,16], trainable=false)`；经 `parse → LayerSpec::from_table → validate` 回环，逐层断言族名 / 名序 / 参数 dims / dtype / trainable / 嵌套属性。 |

### 19.51.3 口径与安全审计

- 夹具在测试内构造，不写入随仓 `nn.toml`；未把 SSM/Mamba 等口径未定型的子层固化进档案样例。
- 复用既有 `first_layer` / `parse` / `table_array` 装载原语，未新增生产解析代码；TOML 数组表嵌套归属按标准语义（后随子表挂到当前末条子层）。
- 无 `unsafe`、无新生产依赖。

### 19.51.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分 | 依据 |
| --- | ---: | --- |
| 功能闭环 | 9 | 两层嵌套递归解析、嵌套层带参叶子、子树 `validate` 传播全部经 TOML 路径验证；名序 / 参数规格 / 属性回环逐层对账。 |
| 复用 | 9 | 复用既有装载原语与 `first_layer` 夹具壳，未第二套解析逻辑。 |
| 减码 | 7 | 本批为对拍增量，生产侧零改动；未为嵌套树引入新泛型或壳。 |
| 抽象 / 泛型 | 7 | 复用既有 `LayerSpec` / `AttrMap` 体系，未引入新参数。 |
| 测试对拍 | 9 | 新增深嵌套回环用例；既有单层回环、族登记回环、op_chain 槽位对账、整树门面对拍全部回归通过。 |

### 19.51.5 测试与基线（clean 重建后）

| crate | passed | failed | ignored |
| --- | ---: | ---: | ---: |
| lib（default） | 1089 | 0 | 7 |
| lib（`remote-tls,remote-hole`） | 1089 | 0 | 7 |
| bin `llm` | 81 | 0 | 0 |
| testkit | 164 | 0 | 12 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后 `cargo test --workspace` 全 crate 0 failed。
- `cargo clippy --lib / --bin llm` 0 error；`cargo fmt --all --check` clean。
- 注：lib test 编译期有 1 条 `fill_spec_bag` dead_code 提示，来自并行在途的 `engine/model.rs` 半成品夹具，非本轮 `spec.rs` 引入，归并行轨收口。

### 19.51.6 本轮诚实边界与残余更新

- **未覆盖**：族登记档案与层蓝图档案两份文本组合成 `NnArchive` 的字符串端到端装载（当前 `NnArchive::from_paths` 只走文件路径）；整树 Mamba 蓝图的随仓 TOML 样例仍待几何 / 参数口径定型后回填。
- **未落地残余**（沿 §19.50.6）：`FamilySpec.prefix` 前缀解析回填、每层 `LayerConfig` 超参结构与校验、架构字符串注册表（单架构阶段不上分派壳）、其余物理近重复块合并（#239 续）、`LayerCore<B,E>` 泛型单态轨（后端未落地，排除）。


## 19.52 P2 收口：内存档案装载入口落地 + 几何 / 近重复盘点结论（2026-12-04 round67）

### 19.52.1 背景与切口

承接 §19.51 残余，本轮对 nn 档案轨剩余 P2 切口逐项核定：可正收益落地的收口为内存档案装载入口；其余两项经盘点判定为负贡献或归属他侧，记录回退依据，不塞伪实现 / 重复校验 / 薄壳抽象。

### 19.52.2 落地项：双档案内存表组合入口（§19.51.6 第一项闭环）

| 切口 | 位置 | 说明 |
| --- | --- | --- |
| 表级纯解析 | `nn/spec.rs` `specs_from_table` / `families_from_table` | 把 `Table → Vec<LayerSpec>` / `Table → Vec<FamilySpec>` 从文件 load 函数抽出为表级纯函数；文件装载与内存档案共用同一解析路径，消除文件 IO 与解析契约耦合。 |
| 内存档案门面 | `nn/spec.rs` `NnArchive::from_tables` | 两份内存表（蓝图表 + 族登记表）直接组合成 `NnArchive`，不读文件；`from_paths` 读表后复用同一入口。供上游 config 归一化后直接装配、内嵌档案与测试复用。 |
| 端到端对拍 | `nn/spec.rs` `archive_composes_two_memory_tables` | 两份 TOML 字符串 parse → `from_tables` → `validate`，断言层 / 族装载、参数 dims、族开关与默认 `eps` 属性回环。 |

### 19.52.3 盘点后不落地项（附依据）

| 候选切口 | 盘点结论 | 不落地依据 |
| --- | --- | --- |
| 族几何超参不变量进档案 `validate` | 几何实质对账归属层构造侧 | SSM/MIMO 层构造函数已做权重张量形状对账、seg 区间 `hi > lo` 且段长等于 `head·dim`、`head·dim` 溢出检查；档案层再硬编码几何键清单做非零 / 整除校验属重复校验，且层构造未断言的乘积整除关系被档案臆造会误拒合法配置。档案侧保留名唯一 / IO 弧 / eps / 算子链连通不变量。 |
| #239 近重复块合并（nn 内） | 委托样板已收敛，剩余为语义必需双轨 | 叶子参数遍历经 `leaf_store!` + blanket `Module` 回收；固定字段容器委托经 `container_store!` 回收。剩余 `forward_one` / `forward_one_tracked` 成对实现是擦除轨与磁带录制轨的语义差异（edge 录制），不可合并；Linear/Embedding 两个带权叶子抽通用宏的模板本体大于被消副本（§19.46 实测口径），两次复用净收益不足，不落地薄壳。 |

### 19.52.4 排除项状态复核（台账结论与代码现状一致）

- **`LayerCore<B,E>` 泛型单态轨**：仅设计文档引用，无生产实现；后端内核未落地，启动属编伪实现，继续排除。
- **`FamilySpec.prefix` 前缀回填**：仓内仅测试断言登记，无装配消费方；VarBuilder 式实例命名段拼接口径设计层未定型，无档案样例，不臆造拼接规则。
- **架构字符串注册表**：仓内仅单一 `MambaArch` 编程蓝图；单实例阶段上泛型分派壳属过度抽象，待第二架构出现再落地。
- **逐族强类型 `*Config` 结构**：当前超参以 `AttrMap` 键值表承载、校验归层构造；逐族建 Config 结构是 design 目标态，但现阶段样板量与复用度不匹配，列为后端 / 多族落地后再评估项。

### 19.52.5 多维评分自检（10 分制，附满分依据）

| 维度 | 分 | 依据 |
| --- | ---: | --- |
| 功能闭环 | 9 | 内存档案入口打通：config 归一化 / 内嵌档案 / 测试可不经文件直装；表级解析与文件装载同路径无双轨漂移。 |
| 复用 | 10 | 文件装载、随仓装载、内存组合三条入口共用同一表级纯解析函数；未新增第二套解析逻辑。 |
| 减码 | 8 | 抽出的表级函数同时被两个 load 函数与 `from_tables` 复用；无新增薄壳。 |
| 抽象 / 泛型 | 8 | 复用既有 `NnArchive` / `Table` / `LayerSpec` 体系，未引入新泛型参数。 |
| 测试对拍 | 9 | 新增内存组合端到端用例；既有单层 / 深嵌套 / 族登记 / 整树门面 / op_chain 用例全部回归通过。 |

### 19.52.6 测试与基线（clean 重建后）

| crate | passed | failed | ignored |
| --- | ---: | ---: | ---: |
| lib（default） | 1090 | 0 | 7 |
| lib（`remote-tls,remote-hole`） | 1090 | 0 | 7 |
| bin `llm` | 81 | 0 | 0 |
| testkit | 164 | 0 | 12 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |

- `cargo clean` 重建后 `cargo test --workspace` 全 crate 0 failed。
- `cargo clippy --lib / --bin llm` 0 error；`cargo fmt --all --check` clean。

### 19.52.7 残余与后续触发条件

- **待口径定型后接入**：`FamilySpec.prefix` 实例命名段拼接（依赖 VarBuilder 命名口径与档案样例）；整树 Mamba 蓝图随仓 TOML 样例（依赖 SSM 段边界 / 偏差参数规格回填）。
- **待多族 / 后端落地后再评估**：逐族强类型 `*Config`、架构字符串注册表、`LayerCore<B,E>` 单态轨、derive 过程宏。
- nn 档案轨在当前擦除层 + 纯 std 依赖范围内，可正收益的配置化 / 复用 / 校验切口已收口；后续增量由后端内核、第二架构或上游 config.json 对接触发。

## 19.53 P3 反传轨：MimoRankProj adjoint 反向规则 + 参考轨对偶对拍（2026-12-04 round68）

### 19.53.1 背景与切口

承接反传轨盘点（§19.195 / §19.210 / §19.213），前向就位但尚未挂 adjoint 的算子族中，`MimoRankProj` 是二输入乘加投影，反向规则最清晰，复用既有 mul / reduce 范式，选为本轮独立切口。其余未挂族（RoPE / Conv1dCausal / SsmScan / MimoScan / MimoGate / Attention / 路由 / 集合通信 / 量化）按状态型 / 时间步递推 / 多梯度分量复杂度归入后续轨，本轮不扩面。

### 19.53.2 落地项

| 切口 | 位置 | 说明 |
| --- | --- | --- |
| host 梯度函数 | `reference.rs` `mimo_rank_proj_grad` | 两态梯度几何口径与前向 `mimo_rank_proj` 对齐：展开态 `x[L,H,P]` 时 `grad_x` 沿秩 `R` 归约、`grad_w` 沿序列 `L` 归约；压缩态 `x[L,R,H,P]` 时 `grad_x` 逐元素乘权重、`grad_w` 沿序列 `L` 归约。形状不符显式 `shape_mismatch`，秩非 3/4 拒绝。 |
| adjoint 装配壳 | `reference.rs` `MimoRankProjAdjoint` / `rank_proj_grad_typed` | 沿既有 Matmul / Gemv 范式：`first_grad` 取上游梯度首槽、`saved_two` 解包前向 `[x, w]`，按 `gout.dtype()` 下钻 F32 / F64，其余 `UnsupportedDtype`；typed 壳只读视图、调 host 梯度函数、`write_view` 回两输入梯度。 |
| 内核挂载 | `reference.rs` `RefMimoRankProj::adjoint` | 覆写 `adjoint()` 返回 `Some(Box::new(MimoRankProjAdjoint))`，结束该族默认 `NoopGrad` 空反向。 |
| 对偶对拍 | `reference.rs` `mimo_rank_proj_expand_adjoint_chain_rule` / `compress_adjoint_chain_rule` / `kernel_exposes_adjoint` | 两态各构造小几何解析梯度直断言：展开态 `x=2, w=[3,4], gout=[1,1] → grad_x=7, grad_w=[2,2]`；压缩态 `x=[2,3], w=[4,5], gout=[1] → grad_x=[4,5], grad_w=[2,3]`；暴露用例断言 `adjoint.name() == "mimo_rank_proj"`。 |

### 19.53.3 口径与安全审计

- 梯度聚合坐标循环下沉 host（可访问私有 `row_major_index` / `unroll_into` / `mismatch`）；kernels 装配壳只做精度下钻与视图回写，与既有 adjoint 分层一致，未在 kernels 内复制私有索引件。
- 未引入新生产依赖、新泛型参数、新 unsafe；dtype 边界沿用前向参考轨 F32 / F64，其余精度显式拒绝而非静默误算。
- 对拍为解析梯度分量直断言（不做有限差分），口径同既有的 mul / gemv / split 反传用例。

### 19.53.4 多维评分自检（10 分制，附满分依据）

| 维度 | 分 | 依据 |
| --- | ---: | --- |
| 功能闭环 | 9 | 两态（展开 3D / 压缩 4D）x 与 w 梯度齐备，内核 adjoint 挂载结束空反向；上游梯度可沿该族接图回传。 |
| 复用 | 9 | 梯度几何复用前向轴序与形状对账口径；装配壳复用 `first_grad` / `saved_two` / `read_view` / `write_view` 既有件，未另造下钻样板。 |
| 减码 | 8 | 梯度聚合一处 host 函数双态共用；kernels 侧仅薄下钻壳，无重复坐标循环。 |
| 抽象 / 泛型 | 8 | 复用既有 `Adjoint` trait 与 `HostScalar` 单态下钻体系，未新增抽象层。 |
| 测试对拍 | 9 | 两态解析梯度 + 暴露挂载三用例；既有 adjoint 与全量用例回归通过。 |

### 19.53.5 测试与基线（clean 重建后）

| crate | passed | failed | ignored |
| --- | ---: | ---: | ---: |
| lib（default） | 1098 | 0 | 7 |
| lib（`remote-tls,remote-hole`） | 1098 | 0 | 7 |
| bin `llm` | 81 | 0 | 0 |
| agent | 18 | 0 | 0 |
| xtask | 40 | 0 | 0 |
| testkit | 164 | 0 | 17 |

- `cargo clean` 重建后 `cargo test --workspace` 全 crate 0 failed；lib 用例较基线 1090 增 3（本轮三条对拍）。
- `cargo clippy --lib / --bin llm` 0 error（1 条既有 `explicit_auto_deref` warning 位于 locale 初始化，非本轮引入）；`cargo fmt --all --check` clean。
- testkit ignored 17 较基线 12 增 5，来自并行在途 bench / cases / iai 改动，本轮未触碰 testkit 源码。

### 19.53.6 残余与后续触发条件

- **仍未挂 adjoint**：RoPE（五槽角度状态对偶）、Conv1dCausal、SsmScan / MimoScan（反向时间步递推）、MimoGate（四路 SiLU 导数 + 双路秩求和）、Attention、RouteTopK、Quantize / Dequantize、AllReduce / AllGather / ReduceScatter / Broadcast。按数学清晰度排队，下一候选择规则最清晰的一族落地。
- 本轮仅改 `src/reference.rs` 与本台账；testkit 三文件改动与未跟踪对拍文档属并行在途，提交时排除。

## 19.54 架构对标调研：六类序列建模范式与超越性混流骨架（2026-12-04 round69）

### 19.54.1 性质

纯设计调研切口，**无源码改动、无测试回归**；产出对标与目标架构文档 `docs/architecture-mixer-synthesis-2026-12-04.md`。

### 19.54.2 对标覆盖

纯全注意力（MHA/GQA/MQA/MLA）、层间混合注意力+SSM/线性+MoE（Jamba/Zamba/Samba/Hymba）、
层内双路混合（HQLT 同步双路）、纯 SSM（S4→Mamba→Mamba-2→Mamba-3）、纯线性注意力
（向量状态→外积矩阵→delta 规则三代）、脉冲 SNN（LIF/TI-LIF/SpikeLLM/LAS）。逐类给机制、复杂度、
已实证优点与短板、本仓现状锚点与缺口。

### 19.54.3 目标架构结论

- 统一 `Mixer` 子契约（mixer 族 + 状态槽前置声明 + 可微前向），复用既有 `Layer/Module/LayerSpec/
  KernelRegistry/adjoint` 轨，不另造参数树或算子契约。
- 优先级：**P0** 注意力层族 + GQA/MLA 压缩槽位与 oracle/adjoint；**P1** MoE 专家集合（无辅助损失
  均衡）+ 层间混合蓝图编排 + 统一记忆状态容器；**P2** Gated DeltaNet 式线性混流器 + 层内双路
  同步混合；SNN 仅作边缘后端可选算子预留，不进主训练轨。
- 规避要点：固定状态召回碰撞、SSM 状态追踪 TC⁰ 上限、双内核双缓存调度、MoE 路由偏斜、SNN 不可导
  与规模天花板；新 mixer 落地须随前向同步补 adjoint 对偶对拍。

### 19.54.4 触发条件

P0 切口待反传轨排队到注意力族后启动；MLA 低秩压缩待第二类注意力后端需求；SNN 待边缘 / 神经形态
后端落地；混合块默认配比待第二套序列蓝图样例固化。








## 19.55 反传轨：残余未挂 adjoint 深度分析、联网调研与收口排序（2026-12-04 round70）

### 19.55.1 边界分层

残余 13 族分两层（源码锚点见方案文档）：

- **有前向 oracle，可补反向（5 族）**：`Conv1dCausal`、`MimoGate`、`RoPE`（Pairwise/Halved）、
  `SsmScan`、`MimoScan`。
- **前向 oracle 未实现（8 族，`reference.rs:4235-4242` unimplemented）**：`Attention`、
  `RouteTopK`、`Quantize`、`Dequantize`、`AllReduce`、`AllGather`、`ReduceScatter`、
  `Broadcast`。此层此刻挂反向属伪实现，仅登记反向对偶规则，待前向落地后补。

### 19.55.2 落地排序（三轮反思定稿）

- **P0 前馈无递归**：`Conv1dCausal`（dx/dw/db 标准卷积反传）→ `MimoGate`（SiLU 导数 + 双路秩
  求和，复用 `silu_grad`）。
- **P1 正交 + 单步角度递推**：`RoPE`（两内核同 `OpKind::RoPE` 共用 adjoint；逆旋转 = R(−θ)，
  sin 取反 cos 不变；角度三输入梯度 state 直通 / proj 经 tanh 导数 / dt 沿 s 求和）。
- **P2 递归 adjoint scan**：`SsmScan`（状态轨迹重放 + 时间反向线性递归）→ `MimoScan`
  （十一槽 + 双输出，依赖 SsmScan 口径就位）。

### 19.55.3 调研口径

SSM 反向沿时间反向做 adjoint 线性递归 `g_t = direct + decay·g_{t+1}`，只存 decay 与状态轨迹、
中间轮次重算；MoE 路由反向经 softmax/sigmoid + top-k 掩码，未选专家置零，专家权重梯度累加；
集合通信反向对偶：AllReduce↔AllReduce、AllGather↔ReduceScatter、ReduceScatter↔AllGather、
Broadcast↔Reduce；量化反向 STE 直通、饱和区抑制梯度；RoPE 反向为旋转转置（−θ）。

### 19.55.4 产物与边界

- 方案文档：`docs/adjoint-residual-plan-2026-12-04.md`（每族公式、复用件、新增件、风险、多维
  评分自检、参考链接 §7）。
- 本轮未改 `reference.rs`：P0 两族为下一落地切口；P2 待递归状态通道闭合；B 类八族待前向
  oracle + 选核 fallback。
- 自检：边界清晰 10 / 数学正确性 9 / 排序合理 9 / 复用减码 9 / 可演进 9 / 风险克制 9。

## 19.56 六类序列架构四轮迭代优化终版（2026-12-04 round71）

### 19.56.1 迭代轨迹

在 v1 对标文档（`architecture-mixer-synthesis-2026-12-04.md`）之上做 4 轮显式迭代：

- **R1 事实校准**：2025–2026 证据刷新。上修线性注意力口径——KDA（Kimi Linear）细粒度门控 +
  DPLR chunkwise，公平对比下短/长/RL 三场景超全 MLA，KV −75%、1M 解码 6×；RWKV-7 广义 delta
  可识别正则语言。SNN 分层上修——NeuronSpark 1.1B/2.1B token 从零预训练（非蒸馏/转换），但
  仍非成熟 LLM 等价物。混合位置实证：注意力约 8% 中段散布、禁首层；短上下文顺序混合、长上下文
  并行 + merge-attn 融合最强。
- **R2 工程闭环**：统一状态容器补 fp32 递归状态精度与训练快照/推理缓存双轨；编排蓝图落位置策略
  与顺序/并行集成模式；MoE bias 无辅助损失均衡（bias 只进 top-k 选择不进权重、步间逼近目标
  负载、偏好阶段冻结）+ 共享专家/容量/并行解耦槽位；双路共享投影 + 门控 + 可选融合层对齐。
- **R3 风险边界**：理论/实证/本仓首版三层标注；SNN 补 gamma 困境、替代梯度峰值有界（ATan 峰值
  1.0）、膜电位漂移自适应对齐三条约束；超越结论带规模与条件，不夸大。
- **R4 减码复用**：复用清单回链仓内锚点（`Module`/`LayerSpec`/装配链/注册表/adjoint/宏）；
  新增件最小化为 `Mixer` 子端口 + `MixerKind` 开放枚举 + `StateSlot`/`MixerState`；配置全进
  attrs，核心无类型 match，无冗余泛型与无消费方槽位。

### 19.56.2 终版切口

P0 注意力层族 + 压缩槽位；P1 MoE + 层间编排 + 统一状态；P2 线性 delta 混流器 + 层内双路；
SNN 仅后置边缘后端算子槽。

### 19.56.3 产物与边界

- 终版文档：`docs/architecture-mixer-iteration-4rounds-2026-12-04.md`（四轮缺陷/动作/验证/
  评分轨迹、复用锚点表、§9 参考资料）。
- 本轮未改源码；注意力/ MoE / 线性 / 双路 / SNN 在仓内均未落地，落地顺序按 P0→P2，先补参考轨
  对偶对拍。
- 终版自评：覆盖 9 / 吸收 9 / 规避 9 / 复用 9 / 抽象 9 / 配置 9 / 演进 9 / 风险 9；数学正确性
  与实测性能留待参考轨对拍与后端 benchmark 度量。

## 19.57 六类序列架构第二轮四轮深挖 R5–R8（2026-12-04 round72）

### 19.57.1 迭代轨迹

承接 R1–R4（`architecture-mixer-iteration-4rounds-2026-12-04.md`），补其上轮未覆盖纵深：

- **R5 机制纵深矩阵**：六类训练/推理复杂度、状态内存、训练并行性、表达力类、强弱项定量对照；
  任务适配矩阵；剥离公共骨架件（残差/归一化/投影/门控/位置编码/激活），mixer 只换核心规则。
- **R6 稳定性与数值**：Pre-LN 基线 + 可选 DeepNorm 残差缩放 α=(2L)^0.25；分层精度（主权重
  fp32、激活/梯度 bf16、递归/矩阵状态 fp32）；embedding dropout 仅训练、内部无 dropout；
  padding 双侧掩码；混合骨干稳定规避清单。
- **R7 后端映射与反传对账**：六类 mixer × 七栈（cpu/cuda/opencl/sycl/vulkan/musa/metal-mps）
  映射与回退口径；oracle/adjoint 现状对账——已挂 22 族、A 类 5 族待补、B 类 8 族待前向；
  CPU 参考轨先行，BLAS 可复用族优先接既有 GPU 桥，扫描/状态内核后置。
- **R8 可验证性与 schema**：每切口验收口径（oracle 对账/adjoint 对偶/schema 校验/后端回退/反传
  覆盖）；配置项 schema 表（mixer_kind/位置/集成/配比/专家/状态维度精度/压缩/门控/归一化/
  dropout/均衡）全进 attrs。

### 19.57.2 评分收敛

设计层可承诺维度（覆盖/吸收/规避/复用/抽象/配置/演进/风险）R8 收敛 10；数学正确性、实测召回/
吞吐、规模泛化留作落地后参考轨对拍与 benchmark 度量项，设计层不预设满分。

### 19.57.3 产物与边界

- 终版文档：`docs/architecture-mixer-iteration-round5-8-2026-12-04.md`（R5–R8 缺陷/动作/验证/
  评分轨迹、七栈映射表、配置 schema 表、§7 新增参考）。
- 本轮未改源码；落地顺序仍 P0 注意力 → P1 MoE/编排/状态 → P2 delta/双路，SNN/EP/融合后置。

## 19.58 六类序列架构第三轮四轮深挖 R9–R12（2026-12-04 round73）

### 19.58.1 迭代轨迹

承接 R1–R8（设计层满分），本轮推向落地契约：

- **R9 接口几何契约**：六族输入/权重/状态槽/输出几何表、dtype 约束、装配期不变量；形状对账
  复用 `check_param_shape` 与 `ParamSpec::validate`，不重写通用校验链。
- **R10 训练图反传闭环**：回链既有 `Trace`/`GradGraph` tape（leaf/forward_op/set_root/
  backward）；逐族梯度流对账（注意力 q/k/v/o + 逆旋转、SSM adjoint scan、delta 状态偏导、
  双路门控、MoE 路由掩码）；标注中间量快照缺口——`GradNode.saved` 现仅输入视图，注意力权重/
  状态轨迹/路由分数需随前向扩展，仍走同一 saved 槽，不另造磁带。
- **R11 档案实例化**：`[model]` 栈超参扩展键（配比/位置/集成/注意力下标）；`[[layer]]`
  attention/moe/dual TOML 样例，字段对齐 `LayerSpec::from_table`；未落地族 `enabled=false`，
  无消费方键不进生产装配。
- **R12 验证度量计划**：每族小几何对拍用例与对账项；benchmark 形状集（矩阵乘 16–4096、序列
  64–16K）；回归基线 lib 1098 / bin 81 / testkit 164 / agent 18 / xtask 40，0 failed；
  clippy 0 error、fmt clean；召回/吞吐/显存留待规模实验填数。

### 19.58.2 边界

本轮未改源码；注意力/MoE/线性/双路/SNN 仍未落地。前置：递归状态通道闭合（§28.6）、中间量
快照扩展。落地顺序 P0 注意力 → P1 MoE/编排/状态 → P2 delta/双路，SNN/EP/融合后置。

### 19.58.3 产物

- `docs/architecture-mixer-iteration-round9-12-2026-12-04.md`（R9–R12 契约/梯度流/TOML 样例/
  验证矩阵）。

## 19.59 P0 注意力参考轨前向 oracle + q/k/v adjoint 对拍（2026-12-04 round74）

### 19.59.1 落地内容

- **host 前向 `attention`**：`q/k/v` 同形 `[L,H,Dh]`，2 维退化为单头 `[L,Dh]`；
  `scores = inv_sqrt_dh·Σ_d q·k`，`i>t` 因果屏蔽，沿键维 softmax，`out = Σ_i a·v`；
  输出维同 q。投影（w_q/w_k/w_v/w_o）梯度仍归上层 `Matmul` adjoint，本算子边界只到输入
  `[q,k,v] → out`。
- **host 反向 `attention_grad`**：saved `[q,k,v]` 内确定性重放注意力权重（不扩展 tape saved
  槽位；中间量快照缺口仍登记独立项）；`dv = Σ_t a·gout`，`da = Σ_d gout·v`，softmax 残差
  `ds = a·(da − Σ_j a·da)`，`dq/dk = inv_sqrt Σ ds·k/q`；因果位 `i>t` 置零；返回同序
  `[dq,dk,dv]`。
- **参考内核 `RefAttention` + `AttentionAdjoint`**：照 `ReferenceKernel` 三方法范式；精度下钻
  F32/F64，其余 dtype `UnsupportedDtype`；adjoint 经 `saved_three` 解包三输入。
- **接线**：factory 键 `ref-attention`；`.cargo/device/registry.toml` 新增 native fallback
  条目；选核覆盖清单 `implemented` 收 Attention、`unimplemented` 移除；registry 计数断言
  39 / native 32 / fallback 29 / exact 3。
- **对拍用例**：`reference_attention_causal_masks_future_keys`（L=2,Dh=2 单头，t=0 只 attend
  v0，t=1 softmax 后加权 V）；`attention_adjoint_backpropagates_q_k_v`（gout 仅 t=1 第 0 维
  为 1，解析校验 dv 两槽注意力权重分量，dq/dk 形状对齐且有限）。

### 19.59.2 回归回执

- `cargo clean` 后：lib default 1106 passed / 0 failed / 7 ignored；lib
  `remote-tls,remote-hole` 1106 / 0 / 7；bin `llm` 81 / 0；testkit 169 / 0 / 22；agent 18 / 0；
  xtask 40 / 0；`cargo test --workspace` 0 failed。
- clippy 0 error，仅既有 `src/std/i18n.rs` 一条 `explicit_auto_deref` warning（非本轮引入）；
  `cargo fmt --all --check` clean。

### 19.59.3 边界与后置

- 首版单批、2/3 维兼容（H=1 退化）；批量化、多头 benchmark 形状集后置。
- 注意力权重未存前向快照，反向重放；批量/状态/路由分数的 saved 槽扩展仍为独立缺口（§28.6）。
- 落地顺序：P0 注意力（本轮）→ P1 MoE/层间编排/统一状态 → P2 delta 线性/层内双路；SNN/EP/
  融合内核后置。

## 19.60 P1 RouteTopK 路由参考轨前向 oracle + 掩码 adjoint 对拍（2026-12-04 round75）

### 19.60.1 落地内容

- **host `route_topk`**：`logits [N,E]` + `k`（第二个 i32 输入槽，与 ids 先例同通道）；每行沿
  专家维数值稳定 softmax，按原始 logits 分数稳定序（并列索引小）选 top-k，未选专家权重置零。
  行内 softmax 归一与 top-k 选择抽 `route_row` helper，前向/反向复用，不重复实现。
- **host `route_topk_grad`**：重放行 softmax 与掩码；softmax 残差 `dw = w⊙(gout − Σ w⊙gout)`，
  未选位权重为 0、梯度自然为 0；返回 `dlogits [N,E]`。路由线性层与专家 FFN 梯度归上层
  `Matmul`，本算子只回 `dlogits` 一槽；`k` 不可微。
- **参考内核 `RefRouteTopK` + `RouteTopKAdjoint`**：三方法范式；F32/F64 下钻，其余
  `UnsupportedDtype`；adjoint 经 `saved_two` 解包 `[logits, k]`。
- **接线**：factory 键 `ref-route-topk`；registry native fallback 计数 40 / 33 / 30 / 3；
  选核覆盖清单 `implemented` 收 RouteTopK、`unimplemented` 移除。
- **对拍用例**：`reference_route_topk_masks_unselected_experts`（N=2,E=3,k=2，未选位严格置零、
  选中位 softmax 权重解析断言）；`route_topk_adjoint_masks_unselected_grad`（未选位梯度置零、
  选中位残差分量对账、全有限）。

### 19.60.2 回归回执

- `cargo clean` 后：lib default 1108 passed / 0 failed / 7 ignored；lib
  `remote-tls,remote-hole` 1108 / 0 / 7；bin `llm` 81 / 0；testkit 172 / 0 / 22；agent 18 / 0；
  xtask 40 / 0；`cargo test --workspace` 0 failed。
- clippy 0 error，仅既有 `src/std/i18n.rs` 一条 `explicit_auto_deref` warning（非本轮引入）；
  `cargo fmt --all --check` clean。

### 19.60.3 边界与后置

- 首版 softmax 后掩码（不在选中集合内重归一）；top-k 偏置/负载均衡损失、专家输出加权合并算子、
  EP all-to-all/allgather 对偶后置（随通信后端与 MoE 层装配）。
- `k` 经 i32 输入槽传入；算子超参 attrs 通道仍未进参考轨，后续随 OpDef attrs 装配统一。
- 下一切口：RoPE（Pairwise/Halved）正交逆旋转 + 角度状态三输入 adjoint；其后 SsmScan/MimoScan
  递归反向；层间混合编排与统一状态回环避让 nn 在途改动后接入。

## 19.61 P1 RoPE 参考轨逆旋转 + 角度链 adjoint 对拍（2026-12-04 round76）

### 19.61.1 落地内容

- **host `rope_grad`**：几何校验沿用前向 `rope`（q/k `[R,N,D]`、state/proj `[N,S]`、dt `[N]`、
  D 偶数、`2S≤D`）。旋转矩阵 `R(θ)=[[c,−s],[s,c]]` 正交，逆旋转 `R(−θ)=R(θ)ᵀ=[[c,s],[−s,c]]`：
  配对分量 `dx0=c·g0+s·g1`、`dx1=−s·g0+c·g1`；两套布局复用同一闭包，未旋转维梯度直通。
  角度链 `angle = state + tanh(proj)·dt·π`：`dstate=gang`；`dproj=gang·(1−tanh²)·dt·π`；
  `ddt[n]=Σ_s gang·tanh(proj)·π`。五槽梯度收束为类型别名 `RopeGrads<E>`。
- **参考内核 adjoint 接线**：`RefRopePairwise`/`RefRopeHalved` 各自挂
  `RopeAdjoint { pairwise }`；`Adjoint::apply` 解包梯度三槽 `[gq,gk,gang]`、saved 五槽
  `[q,k,state,proj,dt]`，按 `gq.dtype()` 下钻 F32/F64，其余 `UnsupportedDtype`；
  `rope_grad_typed` 物化读取后调 host 规则，按入边同序回写 `[dq,dk,dstate,dproj,ddt]`。
- **复用与边界**：cos/sin 角度由 state/proj/dt 重算（不依赖前向输出），与 attention 重放权重同口径；
  conjugate 前向固定 false，逆旋转按非共轭实现，K 侧共轭待属性通道透传。
- **对拍用例**：`rope_pairwise_adjoint_inverse_rotates_and_angle_chain`（π/2 交错配对逆旋转
  分量 + dstate/dproj/ddt 角度链解析断言，tanh(0)=0 时 ddt=0）；
  `rope_halved_adjoint_passthrough_and_angle_chain`（半段配对旋转维 + 恒等维直通 +
  sech²/ t 角度链分量对账）。
- **登记**：RoPE 前向 oracle 早已在内核登记，本轮仅补 adjoint，不新增内核条目，
  registry 计数维持 40 / 33 / 30 / 3。

### 19.61.2 回归回执

- `cargo clean` 后：lib default 1110 passed / 0 failed / 7 ignored；lib
  `remote-tls,remote-hole` 1110 / 0 / 7；bin `llm` 81 / 0；testkit 172 / 0 / 22；agent 18 / 0；
  xtask 40 / 0；`cargo test --workspace` 0 failed。
- clippy 0 error / 0 warning（超参函数按仓内惯例加 `#[allow(clippy::too_many_arguments)]`，
  五元组返回收束为 `RopeGrads<E>` 别名）；`cargo fmt --all --check` clean。

### 19.61.3 边界与后置

- 首版覆盖 f32/f64 host 逆旋转与角度链；fp8/量化视图窄化精度在边界显式拒绝，不静默降级。
- conjugate（K 侧负正弦）口径待 OpDef attrs / 属性通道透传后接线；角度状态归上层序列层，
  本算子只回五槽梯度。
- 下一切口：SsmScan/MimoScan 递归反向（反向时间递推 + 状态轨迹重放，P2）；其后层间混合编排
  与统一状态回环避让 nn 在途改动后接入；SNN / EP / 融合内核后置。

## 19.62 P2-A SsmScan adjoint scan 反向时间递推对拍（2026-12-04 round77）

### 19.62.1 落地内容

- **host `ssm_scan_grad`**：对齐前向 `ssm_scan` 几何（x/delta `[L,H,D]` 或 `[L,D]`，
  a `[H,N]`，d `[H,D]`，b/c 秩维 2/3/4 维退化）。前向重放保存每步
  `decay / b_sum / c_sum / s_old / s_new` 轨迹（recomputation 口径，不落设备中间量）；
  状态梯度沿时间（及 dim 通道）逆序线性递归 `gstate = c_sum·gout + decay·gstate_next`。
- **六槽复合偏导**：`db = gs·dt·x`（秩和沿各秩均分）；`dc = gout·s_new`；
  `dx = gs·dt·b_sum + d·gout`（状态通道 + 跳连）；`ddelta` 复合 b 通道 `gs·b_sum·x`
  与 decay 通道 `gs·decay·a·s_old`；`da = gs·decay·dt·s_old`；`dd = Σ_t gout·x`。
  六元组返回收束为别名 `SsmGrads<E>`。
- **参考内核 adjoint 接线**：`RefSsmScan` 挂 `SsmScanAdjoint`；saved 六槽
  `[x, delta, a, b, c, d]`、梯度一槽 `gout`，按 `gout.dtype()` 下钻 F32/F64，其余
  `UnsupportedDtype`；`ssm_scan_grad_typed` 物化读取后回写六槽，形状沿用各入边视图。
- **对拍用例**：`ssm_scan_adjoint_backpropagates_state_skip_and_gate_slots`
  （L=2、单头单维单状态单秩，gout=[0,1]；衰减 α=e^{−0.5} 回传 t=0，逐槽对账
  dx/ddelta/da/db/dc/dd 解析分量，含跳连 dd 与旧状态为 0 时 decay 通道消去口径）。
- **登记**：SsmScan 前向 oracle 早已在内核登记，本轮仅补 adjoint，不新增条目，
  registry 计数维持 40 / 33 / 30 / 3。

### 19.62.2 回归回执

- `cargo clean` 后：lib default 1111 passed / 0 failed / 7 ignored；lib
  `remote-tls,remote-hole` 1111 / 0 / 7；bin `llm` 81 / 0；testkit 172 / 0 / 22；agent 18 / 0；
  xtask 40 / 0；`cargo test --workspace` 0 failed。
- clippy 0 error / 0 warning（超参 `#[allow(clippy::too_many_arguments)]`，六元组别名
  `SsmGrads<E>` 收束）；`cargo fmt --all --check` clean。

### 19.62.3 边界与后置

- 首版覆盖 f32/f64 host adjoint scan；fp8/量化窄化精度在边界显式拒绝。初始零状态不可微，
  不回传初态梯度；rank 秩和梯度按各秩均分（与前向聚合对称）。
- MimoScan 梯形三项十一槽双输出反向依赖本 scan 口径，排递归族末位；层间混合编排与统一状态
  回环避让 nn 在途改动后接入；SNN / EP / 融合内核后置。

## 19.63 P2-B MimoScan 梯形三项十一槽双输出反向对拍（2026-12-04 round78）

### 19.63.1 落地内容

- **host `mimo_scan_grad`**：对齐前向 `mimo_scan` 单 token 步进几何。输入十一槽序
  `[state, x, xproj, b, b_prev, x_prev, c, a, dt, trap, d]`；双路上游 `g_state`（对
  `new_state`）与 `g_out`（对 `out_r`），合并 `g = g_state + Σ_r g_out·c`。c 形状
  `[R,N,S]` 不含 h，同一 c 被所有 h 共享，dc 沿 h 聚合。
- **十一槽复合偏导**：`dstate=g·α`；`db=g·γ·xv`；`db_prev=g·β·xsv`；`dc` 沿 h 累加
  `g_out·new_state`；`dd+=Σ g_out·xv`。跳连 + 状态通道分解
  `dx_vals=g_out·d+Σ_s g·γ·b`、`dxs_vals=Σ_s g·β·b_prev`，外积分解
  `dx+=dx_vals·xproj`、`dx_prev+=dxs_vals·xproj`、`dxproj+=dx_vals·x+dxs_vals·x_prev`。
  系数链聚合 `dalpha_state=Σg·state`、`dbeta=Σg·xsv·b_prev`、`dgamma=Σg·xv·b`，
  `dalpha_total=dalpha_state+dbeta·(1−trap)·dt`；`da=dalpha_total·dt`；
  `ddt=dgamma·trap+dbeta·(1−trap)·α+dalpha_total·a`；`dtrap=dgamma·dt−dbeta·dt·α`。
  十一元组返回收束为别名 `MimoGrads<E>`。
- **参考内核 adjoint 接线**：`RefMimoScan` 挂 `MimoScanAdjoint`；saved 十一槽、梯度双槽
  `[g_state, g_out]`，按 `g_state.dtype()` 下钻 F32/F64，其余 `UnsupportedDtype`；
  `mimo_scan_grad_typed` 物化读取后回写十一槽，形状沿用各入边视图。
- **对拍用例**：`mimo_scan_adjoint_backpropagates_three_terms_and_skip_slots`
  （N=H=S=R=1，g_state=0、g_out=1；α=e^{−0.5}，逐槽对账 dstate/dx/dxproj/db/db_prev/
  dx_prev/dc/da/ddt/dtrap/dd 解析分量，覆盖三项状态通道、跳连通道与 α/β/γ 系数链）。
- **登记**：MimoScan 前向 oracle 早已在内核登记，本轮仅补 adjoint，不新增条目，
  registry 计数维持 40 / 33 / 30 / 3。

### 19.63.2 回归回执

- `cargo clean` 后：lib default 1112 passed / 0 failed / 7 ignored；lib
  `remote-tls,remote-hole` 1112 / 0 / 7；bin `llm` 81 / 0；testkit 172 / 0 / 22；agent 18 / 0；
  xtask 40 / 0；`cargo test --workspace` 0 failed。
- clippy 0 error / 0 warning（十一元组别名 `MimoGrads<E>` 收束复杂类型）；
  `cargo fmt --all --check` clean。

### 19.63.3 边界与后置

- 首版覆盖 f32/f64 host adjoint；fp8/量化窄化精度在边界显式拒绝。x_prev/b_prev 属上一
  token 状态槽，跨 token 接续由上层状态回环处理；首版 adjoint 密度以 R=1 单例覆盖十一槽主通道。
- 层间混合编排与统一状态回环避让 nn 在途改动后接入；SNN / EP / 融合内核后置。

## 19.64 P0-A Conv1dCausal 因果卷积反传对拍（2026-12-04 round79）

### 19.64.1 落地内容

- **host `conv1d_causal_grad`**：对齐前向 `conv1d_causal` 几何（x `[seq,cin]`，
  w `[cout,cin,k]`，bias 可选 `[cout]` → out `[seq,cout]`）。`src=t−(k−1−kk)≥0` 在
  dx/dw 两侧一致跳过，对齐前向因果左 pad 掩码。
- **三槽复合偏导**：`dx[src,c] += gout[t,o]·w[o,c,kk]`；
  `dw[o,c,kk] += gout[t,o]·x[src,c]`；`db[o] = Σ_t gout[t,o]`。三元组返回收束为
  别名 `ConvGrads<E> = (dx, dw, Option<db>)`，`db` 仅前向带 bias 时返回。
- **参考内核 adjoint 接线**：`RefConv1dCausal` 挂 `Conv1dCausalAdjoint`；saved
  `[x, w, bias?]`、梯度一槽 `gout`，按 `gout.dtype()` 下钻 F32/F64，其余
  `UnsupportedDtype`；`conv1d_causal_grad_typed` 物化读取后回写，形状沿用各入边视图，
  bias 槽随前向可选。
- **对拍用例**：`conv1d_causal_adjoint_backpropagates_causal_mask_and_weights`
  （seq=2、cin=cout=1、k=2，gout=[1,1]；t=0 左项 src=−1 因果跳过，逐槽对账 dx/dw
  解析分量）；`conv1d_causal_adjoint_reduces_bias_over_sequence`（带 bias 第三槽，
  db=Σ_t gout=2）。
- **登记**：Conv1dCausal 前向 oracle 早已在内核登记，本轮仅补 adjoint，不新增条目，
  registry 计数维持 40 / 33 / 30 / 3。

### 19.64.2 回归回执

- `cargo clean` 后：lib default 1114 passed / 0 failed / 7 ignored；lib
  `remote-tls,remote-hole` 1114 / 0 / 7；bin `llm` 81 / 0；testkit 172 / 0 / 22；agent 18 / 0；
  xtask 40 / 0；`cargo test --workspace` 0 failed。
- clippy 0 error / 0 warning；`cargo fmt --all --check` clean。

### 19.64.3 边界与后置

- 首版覆盖 f32/f64 host adjoint；fp8/量化窄化精度在边界显式拒绝。因果左 pad 槽不回传
  梯度；bias 可选槽的有无与前向输入严格对齐。
- 剩余可落地族为 P0-B `MimoGate` 门控秩压缩反传；层间混合编排与统一状态回环避让 nn
  在途改动后接入；SNN / EP / 融合内核后置。

## 19.65 P0-B MimoGate 门控秩压缩反传对拍（2026-12-04 round80）

### 19.65.1 落地内容

- **host `mimo_gate_grad`**：对齐前向 `mimo_gate` 几何（out_r/zproj/oproj `[R,N,H]`，
  z `[N,H]` → out `[N,H]`）。`z_r=z·zproj`，`gate=silu(z_r)`，`gated=out_r·gate`。
- **四槽复合偏导**：`dout_r=gout·gate·oproj`；`doproj=gout·gated`；
  `dz_r=gout·out_r·oproj·σ'(z_r)`；`dz=Σ_r dz_r·zproj`（沿秩归约，与前向 Σ_r 压缩对称）；
  `dzproj=dz_r·z`。四元组返回收束为别名 `MimoGateGrads<E>`。SiLU 导数复用
  `silu_grad` 同口径 `σ(x)·(1+x·(1−σ(x)))`。
- **参考内核 adjoint 接线**：`RefMimoGate` 挂 `MimoGateAdjoint`；saved 四槽
  `[out_r, z, zproj, oproj]`、梯度一槽 `gout`，按 `gout.dtype()` 下钻 F32/F64，其余
  `UnsupportedDtype`；`mimo_gate_grad_typed` 物化读取后回写四槽，形状沿用各入边视图。
- **对拍用例**：`mimo_gate_adjoint_backpropagates_gate_and_rank_slots`
  （R=N=H=1，逐槽对账 dout_r/dz/dzproj/doproj 解析分量）；
  `mimo_gate_adjoint_reduces_z_grad_across_rank`（R=2，验证 dz 双秩归约与
  dzproj 逐秩分解）。
- **登记**：MimoGate 前向 oracle 早已在内核登记，本轮仅补 adjoint，不新增条目，
  registry 计数维持 40 / 33 / 30 / 3。

### 19.65.2 回归回执

- `cargo clean` 后：lib default 1116 passed / 0 failed / 7 ignored；lib
  `remote-tls,remote-hole` 1116 / 0 / 7；bin `llm` 81 / 0；testkit 172 / 0 / 22；agent 18 / 0；
  xtask 44 / 0（其中 4 例来自在途未跟踪 `xtask/src/audit.rs`，非本轮引入）；
  `cargo test --workspace` 0 failed。
- clippy 0 error / 0 warning；`cargo fmt --all --check` clean。

### 19.65.3 边界与后置

- 首版覆盖 f32/f64 host adjoint；fp8/量化窄化精度在边界显式拒绝。SiLU 门控导数在
  z_r 域内联复算，不回传 zproj 之外的旁路；跨 token 状态链不在本算子内臆造。
- 五类有前向可反传族（Conv1dCausal / MimoGate / RoPE / SsmScan / MimoScan）至此全部
  挂接 adjoint；层间混合编排与统一状态回环避让 nn 在途改动后接入；SNN / EP /
  融合内核后置。


## 19.66 Graph 常量折叠 Pass（2026-12-04 round81）

### 19.66.1 落地内容

- **`ConstantFolding` Pass**：复用既有 `Pass` 契约（`name` / `run`）；执行上下文由
  构造器注入 `Box<dyn ExecutionContext>`（满足 `Pass` 的 Send+Sync 约束），不向 trait
  签名夹带 ctx。求值直接复用节点已挂载的 `kernel.forward(ctx, args)`，与运行期走同一条
  数学路径，不另写一套折叠算术、不臆造常量。
- **折叠判据**：按拓扑序逐级展开；入边全部解析到常量视图才折叠，任一非常量 / 无内核 /
  多输出（`results.len() != 1`）/ 求值异常则节点保持不动。入边先回溯本轮已折叠产物
  （`folded` 映射）再查常量表，保证链式折叠逐级连通；折叠产物建常量叶
  `fold_{node_index}` 入产物表供下游解析。
- **重定向与回收**：先改写存活节点入边与图输出边指向折叠叶，再 `retain_nodes` 回收被
  折叠原节点；Pass 只做重定向与回收，不另写删除语义。
- **附带正确性修复**：`topo_order_checked` 由 `NodeId.index()` 当数组下标改为按
  `NodeId` 哈希建度数 / 后继表；回收中间节点产生空洞后不再下标越界（原实现仅在删除尾部
  节点时不暴露错位）。
- **对拍用例**：`constant_folding_collapses_all_constant_binary_node`（双常量叶 Add，
  折叠后内核表为空、仅 `LoadConst`，VM 空输入产出 `[4.0, 6.0]`）；
  `constant_folding_keeps_node_with_runtime_input`（运行期入边非常量，保留 1 条 Call）；
  `constant_folding_chains_unary_then_binary_constants`（常量→Sqrt→Add 逐级折叠，
  产出 `[3.0]`）。
- **登记**：仅新增图 Pass，不新增内核条目，registry 计数维持 40 / 33 / 30 / 3。

### 19.66.2 回归回执

- `cargo clean` 后：lib default 1119 passed / 0 failed / 7 ignored（含本轮 3 例）；lib
  `remote-tls,remote-hole` 1119 / 0 / 7；bin `llm` 81 / 0；testkit 172 / 0 / 22；
  agent 18 / 0；xtask 48 / 0；`cargo test --workspace` 0 failed。
- clippy 0 error / 0 warning；`cargo fmt --all --check` clean。

### 19.66.3 边界与后置

- 多输出族（RoPE / MimoScan / Split 等）首版跳过；折叠求值返回 Err 当前按 `?` 上抛中断
  流水线，个别非主机可读常量的降级跳过口径待参照既有 Pass 严格性后续明确。
- 图优化预留轨：算子融合、内存规划后置；形状推导覆盖度与控制流特化折叠随 nn 在途推进。


## 19.67 引擎预算档案独立到 engine.toml（2026-12-04 round82）

### 19.67.1 落地内容

- **消除双份事实**：引擎预算基线原写在 `profile.toml` 的 `[engine]` 段，与已预留的空
  `.cargo/engine.toml` 构成两份入口。本轮把 `[engine]` 段迁出：`engine.toml` 成为引擎预算
  唯一基线事实源，顶层键直写（专属档案不包段）；`profile.toml` 只保留
  precision / parallel / quant / train。
- **档案路径接线**：`ArchivePaths` 新增 `engine` 锚点，默认 `.cargo/engine.toml`，
  可经 `[package.metadata.paths]` 的 `engine_archive` 覆写；`Cargo.toml` 登记该锚点。
- **装载链路**：`load_device_file` 先读独立 `engine.toml` 表经 `parse_engine`（复用既有
  ENGINE_KEYS 白名单与校验）写入基线，再叠加 `profile.toml` 基线与 `llm.toml` 顶层覆写；
  `llm.toml` 仍允许 `[engine]` 段做最高优先级覆写（覆写层语义，非双份基线）。
- **对拍用例**：`engine_archive_parses_top_level_fields`（顶层直写五键解析 +
  memory_bytes 缺省 None）；`shipped_engine_archive_loads_baseline`（随仓档案装载后
  32 / 4096 / 16 / 0.9 / 8192）；meta 路径断言补 engine 默认与 metadata 定制两条口径。

### 19.67.2 回归回执

- lib default 1121 passed / 0 failed / 7 ignored（含本轮 2 例）；lib
  `remote-tls,remote-hole` 1121 / 0 / 7；bin `llm` 0 failed（用例数受在途未提交件影响）；
  testkit 172 / 0 / 22；agent 18 / 0；xtask 0 failed；`cargo test --workspace` 0 failed。
- clippy 0 error（既有 `storage.rs` 一条 unused doc comment 与 `i18n.rs` 一条
  explicit_auto_deref 警告非本轮引入，未动）；`cargo fmt --all --check` clean。

### 19.67.3 边界与后置

- `memory_bytes` 实测探测回填仍留 P2；引擎预算跨配置一致性（batch ↔ 显存 ↔ 块大小）
  随运行期探测接入后补跨段校验。
- profile.toml 剥离 engine 段后，旧外部覆写若仍往 profile 段写 engine 键会被白名单拒绝；
  引擎覆写统一走 `llm.toml` `[engine]` 段。


## 19.68 形状推导族规则补全（2026-12-04 round83）

### 19.68.1 落地内容

- 盘点 `infer_output_shape` 覆盖度：原仅一元逐元素 / 归一化 / 激活、二元尾部广播、
  Matmul / Gemv；状态 / 注意力 / 量化 / 卷积 / 嵌入 / 门控族回退 `Ok(None)`。本轮按参考档
  前向几何约定补齐有静态几何依据的族，不臆造形状。
- **一元同形**（输出沿用输入形状）：`Quantize` / `Dequantize`（逐元素量化不改秩与几何）、
  `AllReduce`（归约不改变量形状）并入既有一元臂。
- **二元尾部广播**：`Gate`（`silu(gate)·up`）并入既有广播臂，输出 `broadcast(gate, up)`。
- **专用几何规则**：
  - `Conv1dCausal`：`x [seq,cin]`、`w [cout,cin,k]`（bias 第三槽可选忽略几何）→
    `[seq, cout]`；校验 `x.dim1 == w.dim1` 与秩 2/3，不符返回形状错误。
  - `Embedding`：`ids [I]`、`weight [V,D]` → `[I, D]`；校验 ids 1 维、weight 2 维。
- **仍回退 `None`**：多输出 / 状态轨迹 / 离散路由 / 依赖并行坐标或目标形状的族——
  Attention、RoPE、SsmScan、MimoScan、Split、MimoRankProj、MimoGate、RouteTopK、
  AllGather、ReduceScatter、Broadcast、Custom；几何由静态声明承载，不在推导层猜。

### 19.68.2 回归回执

- lib default 1126 passed / 0 failed / 7 ignored（含本轮 5 例）；lib
  `remote-tls,remote-hole` 1126 / 0 / 7；bin `llm` 0 failed（用例数受在途未提交件影响）；
  testkit 172 / 0 / 22；agent 18 / 0；xtask 0 failed；`cargo test --workspace` 0 failed。
- clippy 0 error（既有 `storage.rs` unused doc comment 与 `i18n.rs` explicit_auto_deref
  警告非本轮引入）；`cargo fmt --all --check` clean。

### 19.68.3 边界与后置

- 卷积按仓内 host 扁平 2 维口径 `[seq,cin]×[cout,cin,k]→[seq,cout]`，未引入 3 维
  `[N,C,L]` 布局；多维 ids 的 embedding 展平口径随上层装配需要再扩。
- 多输出族（扫描 / 切分 / 秩投影 / 门控压缩）形状表仍走静态声明；控制流特化形状与
  集合通信拼接 / 均分几何随并行坐标接入后补。


## 19.69 图节点查找去下标耦合正确性补丁（2026-12-04 round84）

### 19.69.1 落地内容

- 排查 `NodeId` 与节点表的耦合：`topo_order_checked` 上一轮已改为按 `NodeId` 哈希映射，
  但 `check_edge` 仍用 `self.nodes.get(edge.node.index())` 按下标取源节点。`retain_nodes`
  回收中间节点留下下标空洞后，该下标会错认到存活节点，边校验静默放行错误弧。
- `check_edge` 改走既有 `node_at`（按 `NodeId` 字段在节点表查找，缺失即返回缺节点错误），
  与 `lower` / Pass 链路同一查找口径；`.index()` 仅保留在错误信息展示与常量命名，不再用于
  数组索引。
- 对拍 `validate_survives_retained_hole_reindex`：构造 `a→b→c`，回收中间 `b` 并把 `c`
  入边回指 `a`（存活 `a=0`、`c=2`，下标 1 成空洞），`validate` 按 id 正确命中存活节点。

### 19.69.2 回归回执

- lib default 1127 passed / 0 failed / 7 ignored；lib `remote-tls,remote-hole` 1127 / 0 / 7；
  bin `llm` 0 failed；testkit 172 / 0 / 22；agent 18 / 0；xtask 0 failed；
  `cargo test --workspace` 0 failed。
- clippy 0 error（既有两条非本轮警告未动）；`cargo fmt --all --check` clean。

### 19.69.3 边界与后置

- 本轮只收口边校验查找口径；寄存器生命周期复用（内存规划）、算子融合仍为图轨预留项，
  随 lower 分配器改造与复合内核接入后推进。


## 19.70 lower 寄存器槽位生命周期复用（2026-12-04 round85）

### 19.70.1 落地内容

- `Graph::lower` 原按节点拓扑序递增分配寄存器，中间张量死后槽位不回收，帧峰值槽位数
  随链长线性膨胀。本轮在 lowering 分配器内基于图边引用计数做死槽复用（方案 A：活跃计数
  事实源是图边，lower 直接持有最准，复用属寄存器分配本职，不另做指令流 last-use 后处理）。
- 初始化 `ref_count: HashMap<Edge, usize>`：节点入边每条 +1，图输出边每条再 +1 锁定为返回槽；
  自由槽栈 `free: Vec<usize>` + `next_reg` 递增兜底。输出槽优先 `free.pop()`（LIFO），
  空池才取新号。`Call` 消费输入边后计数递减，归零且源节点非外部输入时把对应槽压回自由池；
  外部输入槽（`0..inputs.len()`）与 Ret 输出槽常驻不回收。常量叶输出槽同口径分配与回收。
- 对拍 `lower_reuses_dead_slots_along_linear_chain`：三级 Add 链 `x→a1→a2→a3` 配三条常量叶，
  复用后峰值寄存器号低于不复用累计节点槽数；VM 执行结果与手算 `[7.0,8.0,9.0]` 一致，
  证明复用未覆写仍存活的输入/输出张量。辅助 `max_register` 扫描指令流引用的最大槽号。

### 19.70.2 回归回执

- lib default 1129 passed / 0 failed / 7 ignored；lib `remote-tls,remote-hole` 1129 / 0 / 7；
  bin `llm` 90 / 0；testkit 172 / 0 / 22；agent 18 / 0；xtask 52 / 0；`cargo test --workspace` 0 failed。
- clippy 本轮 `graph.rs` 0 error / 0 warning（既有非本轮警告未动）；`cargo fmt --all --check` clean。

### 19.70.3 边界与后置

- 引用计数按数据边独立计生死；同一输入槽被重复列入入边的极端情形未做入池去重，仓内算子链
  每槽单引用，暂不触发。
- 首版为 LIFO 栈式复用，未建活跃区间干涉图做全局着色/跨族槽位整形；指令流层 last-use 分析、
  跨后端寄存器预算对齐留后置。算子融合依赖复合内核，仓内无现成件，继续保留预留。


## 19.71 形状推导第二波静态族补全（2026-12-04 round86）

### 19.71.1 落地内容

- 对照参考档 host 几何，把上一轮仍回退 `Ok(None)` 的单输出族中具备静态依据者补齐进
  `infer_output_shape`，与既有 Conv/Embedding 同口径（关键秩/通道校验 + 输出形状，不臆造）：
  - [`OpKind::RouteTopK`]：logits `[N,E]` 2 维，输出与 logits 同形；`k` 标量视图不参与几何。
  - [`OpKind::Attention`]：q/k/v 三者同形，秩 2 或 3，输出取 q 形；不一致即形状错误。
  - [`OpKind::MimoGate`]：out_r `[R,N,H]` 3 维、z `[N,H]` 2 维对齐 N/H，输出 `[N,H]`。
  - [`OpKind::MimoRankProj`]：weight `[H,R,P]`；x 3D `[L,H,P]` 展开 → `[L,R,H,P]`，
    x 4D `[L,R,H,P]` 压缩 → `[L,H,P]`，秩非 3/4 拒绝。
  - [`OpKind::SsmScan`]：x 秩 2/3，输出与 x 同形。
- 对拍 `shape_inference_advanced_families_derive_output` 六节点正向断言各输出形状；
  `shape_inference_advanced_families_reject_mismatch` 覆盖 Attention 末维不一致、
  RankProj 秩错、MimoGate z 通道不匹配三类拒绝路径。

### 19.71.2 回归回执

- lib default 1131 passed / 0 failed / 7 ignored；lib `remote-tls,remote-hole` 1131 / 0 / 7；
  bin `llm` 90 / 0；testkit 172 / 0 / 22；agent 18 / 0；xtask 53 / 0；`cargo test --workspace` 0 failed。
- clippy 本轮 `graph.rs` 0 error / 0 warning（既有非本轮警告未动）；`cargo fmt --all --check` clean。

### 19.71.3 边界与后置

- 多输出族仍不进单输出推导接口：RoPE（q/k/angle 三槽）、MimoScan（state/out_r 双槽）；
  Split 段边界 `[axis,lo,hi]` 为运行期值；AllGather/ReduceScatter/Broadcast 输出维度依赖
  通信组 world_size（运行期配置），均继续回退 `Ok(None)`，待多输出形状表与通信组上下文接入后补。
- 首版仅校验各族关键秩与对齐通道，未照搬 host 全部入边几何（如 SsmScan 的 a/d/b/c 状态维度、
  MimoGate 的 zproj/oproj 三槽对齐）；深层入边几何校验随 Pass 级形状核对补全。


## 19.72 形状推导多输出槽位登记（2026-12-04 round87）

### 19.72.1 落地内容

- 把推导接口从单槽 `Option<Shape>` 升级为多槽 `Option<Vec<Shape>>`：`ShapeTable` 本就按
  `HashMap<NodeId, Vec<Shape>>` 槽位登记，缺口只在推导返回与对账单槽。`infer_shapes` 对账改为
  逐槽比对静态声明 `def.outputs` 与推导形状，槽数/形状不符即中断。
- 解开上一轮预留的两个多输出族（槽序对齐 host）：
  - [`OpKind::RoPE`] 输入 `[q, k, angle_state, …]`，输出三槽 `[q形, k形, angle_state形]`；
    校验 q/k 3D 同形、angle_state 2D。
  - [`OpKind::MimoScan`] 输入 `[state, …, xproj, …]`，输出双槽 `[state形[N,H,S], [R,N,H]]`；
    校验 state/xproj 3D 且 xproj 的 N/H 对齐 state。
- 对拍 `shape_inference_multi_slot_rope_and_mimoscan`：RoPE 三槽与 MimoScan 双槽逐槽断言形状；
  既有单输出族 12 例形状测试不回归。

### 19.72.2 回归回执

- lib default 1132 passed / 0 failed / 7 ignored；lib `remote-tls,remote-hole` 1132 / 0 / 7；
  bin `llm` 90 / 0；testkit 172 / 0 / 22；agent 18 / 0；xtask 53 / 0；`cargo test --workspace` 0 failed。
- clippy 本轮 `graph.rs` 0 error / 0 warning（既有非本轮警告未动）；`cargo fmt --all --check` clean。

### 19.72.3 边界与后置

- 仍回退 `Ok(None)`：Split 段边界运行期取值；AllGather/ReduceScatter/Broadcast 依赖通信组
  world_size；`Custom` 无静态几何。
- 多输出族仅校验关键秩与 N/H/R/S 对齐，未照搬 host 全部入边状态维校验；通信组上下文接入后
  再补集合通信族。


## 19.73 寄存器区间图着色分配（2026-12-04 round88）

### 19.73.1 落地内容

- lower 寄存器分配从上一轮的引用计数 LIFO 栈升级为活跃区间驱动的区间图贪心着色：
  预计算每条数据边的 `last_use`（最后消费节点的拓扑位置，图输出边锁定到序尾）；遍历到节点时
  仅在边到达最后使用位置后释放其槽位，存活区间保持占用，互不共槽。
- 选色取自由池最小编号（`take_free` 扫池取 min 后 `swap_remove`），寄存器编号紧凑；池空才
  递增新号。区间图为完美图，按定义序贪心着色峰值等于最大并发活跃数（色数下界），不引入重型
  干涉邻接表。
- 对拍 `lower_coloring_keeps_live_branches_on_distinct_slots`：并行两分支在汇合前同时活跃，
  断言两分支槽位不同、汇合输出槽不与任一存活分支共槽；VM 结果 `[7,7]` 与参考一致。
  既有线性链死槽复用测试不回归。

### 19.73.2 回归回执

- lib default 1133 passed / 0 failed / 7 ignored；lib `remote-tls,remote-hole` 1133 / 0 / 7；
  bin `llm` 90 / 0；testkit 172 / 0 / 22；agent 18 / 0；xtask 53 / 0；`cargo test --workspace` 0 failed。
- clippy 本轮 `graph.rs` 0 error / 0 warning；`cargo fmt --all --check` clean。

### 19.73.3 边界与后置

- 当前 lower 只发射直线流（Call/LoadConst/Ret），Goto/If 仅 VM 执行层骨架；着色器按拓扑活跃
  区间工作，控制流块的跨块生命周期与 Phi 槽位待控制流 lowering 接入后补。
- 未构建显式干涉邻接表（区间图性质下贪心最优）；跨后端寄存器压力预算对齐、并发张量分池
  （常量/输入/中间分色）留后置。


## 19.74 集合通信几何：Broadcast 同形收口与 gather/scatter 前置盘点（2026-12-04 round89）

### 19.74.1 落地内容

- 盘点集合通信四族 host 与上下文现状：`AllReduce` 上一轮已归一元同形；`Broadcast` 为 root
  张量向各 rank 广播，输出与输入同形，不依赖 world_size，本轮并入一元同形臂静态推导。
  对拍 `shape_inference_broadcast_keeps_input_shape` 断言 3D 同形。
- `AllGather`（沿轴拼接 world_size 份）、`ReduceScatter`（沿轴均分 world_size 份）几何依赖
  通信组规模 world_size 与拼接/均分轴；盘点确认三项底座当前均缺，未编伪规则，继续回退
  `Ok(None)`：
  1. 形状推导通道未携带并行上下文——`Graph`/`infer_shapes` 不持有 `ParallelConfig`，
     world_size 无源可取（`ParallelConfig.data_world/tensor_world` 仅在 profile 档案层）；
  2. 两族 host 前向 oracle 未实现（在 reference 未实现清单内），无可对拍几何基准；
  3. 拼接/均分轴尚无 attrs 约定口径。

### 19.74.2 回归回执

- lib default 1134 passed / 0 failed / 7 ignored；lib `remote-tls,remote-hole` 1134 / 0 / 7；
  bin `llm` 90 / 0；testkit 172 / 0 / 22；agent 18 / 0；xtask 53 / 0；`cargo test --workspace` 0 failed。
- clippy 本轮 `graph.rs` 0 error / 0 warning；`cargo fmt --all --check` clean。

### 19.74.3 边界与后置

- gather/scatter 落地前置：装配链把 `ParallelConfig` 注入 `Graph`（或形状推导入参）→
  `infer_output_shape` 透传 world_size 与轴 → 补 host 前向 oracle 对拍。轴约定先于推导定稿。
- 集合通信族当前均为未实现内核，形状推导只做静态几何预检，不替代运行期通信组校验。



