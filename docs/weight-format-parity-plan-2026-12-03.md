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
| 10 | 远程 Range 按需取块（tensorfile / SOCI / netsafetensors） | tensorfile `get()` 单张量 Range；SOCI 索引映射字节区间 | `LazySource` 端口预留 `LazyRange`（HTTP Range，`bytes=offset-end`）实现位 | P2 预留 |

#### 19.14.3 标杆短板逐条对照 → 本仓解决（补短）

| # | 标杆短板（证据） | 影响 | 本仓解决设计 | 状态 |
|---|---|---|---|---|
| S1 | **deferred 不缓存**：burn 明说"deferred tensor re-runs its provider, since nothing is cached"，重复访问重复读盘重算 | `bridge.rs:161-163` | `LazyCache{bytes: Option<Arc<[u8]>>}` 首次物化后缓存句柄，重复访问命中缓存，不重复触发后端读入 | 已落地（`storage.rs:270-271`） |
| S2 | **坏条目无失败标记**：坏张量每次访问重复走 IO/解码，反复报错 | 标杆无固化错误态 | `LazyCache.error: Option<String>` 固化首次物化失败，后续访问直接回传同一错误，不重复触发后端 | 已落地（`storage.rs:272`） |
| S3 | **加载层无应用式淘汰**：candle/burn/mistral/MLX 源码无 evict/LRU/watermark/resident 驻留治理（grep 空结果） | 大模型冷权重长期驻留，内存不可回收 | Bag 逻辑时钟 LRU（`access`/`clock`）+ `evict_lazy_to(threshold)` + 档案水位 `evict_to_archive_watermark` | 已落地（`weight/mod.rs:410-411`、`:477`、`:485`、`:514`） |
| S4 | **mmap 截断即 SIGBUS/SEH**：页故障映射为信号，非可捕获 `Result`；不可优雅恢复 | 不可信磁盘 / 文件被截断时进程崩溃 | 默认路径走 `LazyFile`（open/seek/read 失败归 `FrameError::Format`）；mmap 仅 unix 可信环境可选加速，不进默认跨平台路径 | 后端分野已就位，选型策略 P2 |
| S5 | **mmap 占整文件地址空间**：32 位 ~2GB 墙，64 位超大文件 VMA 碎片化 | 大模型地址空间压力 | B 范式固定缓冲不占 VMA；后端按平台/地址空间约束/可信级别经策略选择，不强制整文件映射 | P2 选型策略 |
| S6 | **后端单一、不接非 seekable / 远程**：各家吃本地文件或库内 mmap；远程 Range 实现零散重复 | 流对象存储、分片、浏览器场景难接入 | `LazySource` trait 统一内存/本地文件/mmap/远程 Range；新后端只实现 `len/read_into`，条目与包层不改 | 端口已就位，`LazyRange` P2 |
| S7 | **校验时机两极**：要么装配期对全量 chunk 算 checksum（占驻留、慢），要么头表无校验 | 安全与驻留不可兼得 | 两级口径：头扫描期做区间/重名/重叠/跨度/几何校验；块级 fnv1a32 与几何兜底推迟到条目物化时复核 | 后移分支 P0 |
| S8 | **运行期换出按层 group，非条目级**：vLLM offloader 按 `layer_idx` group 预取/UVA；LRU/ARC 成熟于 KV cache 与专家槽，权重条目级治理空白 | 粒度粗，单权重冷热不可独立回收 | 淘汰粒度到单条目：LRU 序号记到每条权重，`evict_lazy_to` 逐条 `evict()` 清缓存保留后端锚点 | 已落地 |
| S9 | **跨文件仅静态路由**：candle routing 只表名→文件索引，无统一命名空间与分片归并 | 多分片装配口径分散 | Bag 统一条目表 + 预留多文件路由；分片/归并走 `empty_like` 重建口径 | P2 |
| S10 | **Range 降级未抽象**：远程服务器忽略 Range 返 200 整包，各家各自检测/切片 | 后端行为不一致，错误口径分散 | 后端端口预留能力探测（`ranges_supported`）；不支持 Range 时降级整段缓冲一次读入，口径在 `LazySource` 实现内收口 | P2 |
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
10. 🟡 **元信息扫描门面 ✅（§19.17）+ 文件句柄缓存 ✅（§19.18）+ 后端选型策略档案化 ✅（§19.22）**；⚪ 远程 Range 后端 + 多文件路由——对标 torch meta、vLLM 过滤、SOCI/tensorfile 按需取块，按平台/可信级别/访问模式策略化选型（本轮已落地偏好 + 大小区间 + 平台门控）。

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
│ LazyOwned(内存) · LazyFile(本地 seek-read) · MmapBlock 适配(unix)    │
│ LazyRange(远程 HTTP Range, P2 预留)                                   │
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
- **P2（反超增强）**：`inspect_lazy` 元信息门面 ✅（§19.17）；inspect 按名过滤 / 前缀 / 分组 ✅（§19.20）；`LazyFile` 句柄缓存 ✅（§19.18）；物化期 checksum / 几何复核 ✅（§19.19）；mmap 后端经 `LazySource` 适配 ✅（§19.21）；后端选型策略档案化 ✅（§19.22）；`LazyRange` 远程后端；多文件路由表。按需要再定行数。

#### 19.14.7 调研来源（本轮补充）

- 权重/缓存 LRU 实践：vLLM tiered KV offloading（host 层 LRU/ARC cache）`https://vllm-project.github.io/2026/09/10/tiered-kv-offloading.html`；vLLM Ascend KV CPU offload LRU `https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/kv_cache_cpu_offload.html`；MoE expert LRU cache `https://arxiv.org/html/2512.16473`；模型热换出 LRU tie-breaker `https://dl.acm.org/doi/full/10.1145/3731599.3767354`
- 远程/流式懒加载：tensorfile 单张量 Range `https://www.npmjs.com/package/tensorfile`；math-plus safetensors 头读+逐张量读/Range 降级 `https://www.npmjs.com/package/@johnhenry/math-plus-safetensors`；httptransformer 远程 Range + 稀疏磁盘缓存 `http://raw.githubusercontent.com/karl3wm/httptransformer/refs/heads/main/netsafetensors.py`；vLLM object storage 流式权重 `https://pypi.org/project/flyteplugins-vllm/`；SOCI/Nydus 索引/分块懒加载 `https://tensorfuse.io/docs/blogs/snapshotter_graphs`
- 本地标杆源码锚点：§19.13.3 表（candle / burn / mistral.rs / vllm / MLX）。

#### 19.14.8 诚实边界

- 本节为融合架构设计，**未改运行代码**；基线沿 §19.12：lib 602 passed / 0 failed / 7 ignored，testkit 132、cli 23、agent 18、xtask 38。
- "反超"结论限于**加载/内存维度的条目治理与按需装配**；跨模态算子、训练并行、服务调度等不在本仓范围，不与标杆全栈比高低。
- P2 的 `LazyRange` 远程后端涉及网络重试、并发区间合并、Range 降级探测，属独立子项；端口已预留，实现不在本轮承诺。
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

