# 六类序列架构第二轮四轮深挖（R5–R8，2026-12-04）

> 承接：`docs/architecture-mixer-iteration-4rounds-2026-12-04.md`（R1–R4，自评全 9）。
> R1–R4 已完成事实校准、工程闭环、风险边界、减码复用；本轮 R5–R8 补其上轮未覆盖的纵深维度：
> 机制定量矩阵、训练稳定性与数值口径、七后端映射与反传对账、可验证性与配置 schema 闭环。
> 证据回链公开论文 / 官方文档（§9）；仓内结论回链源码锚点；未落地能力标「源码未体现」。

---

## 0. 第二轮迭代轨迹

| 轮次 | 主题 | 上轮遗留缺陷 | 优化动作 | 验证口径 | 收敛 |
| --- | --- | --- | --- | --- | --- |
| R5 | 机制纵深矩阵 | 优缺点为定性条目，缺统一度量轴（复杂度/并行/表达力/任务适配）与公共骨架件口径 | 建六类定量对照表 + 任务适配矩阵；剥离共用外壳与 mixer 核心 | 复杂度口径回链来源；可落地度回链仓内锚点 | 覆盖/吸收 9 → 10 |
| R6 | 稳定性与数值 | 未覆盖归一化位置、残差缩放、混合精度、dropout、padding 掩码等稳定训练手段 | Pre-LN 基线 + 可选 DeepNorm 缩放；状态/主权重/激活分层精度；掩码口径；混合骨干稳定规避 | 每条映射既有 `RmsNorm/LayerNorm/Residual` 件或 attrs，不臆造内核 | 风险/配置 9 → 10 |
| R7 | 后端映射与反传对账 | 七栈适配与 adjoint 覆盖未逐族对账 | 六类 mixer × 七栈映射表；oracle/adjoint 现状清单；chunkwise 后端优先级 | 回链 `OpKind` 登记表、`reference.rs` unimplemented 清单、22 族 adjoint | 复用/演进 9 → 10 |
| R8 | 可验证性与 schema 闭环 | 切口有优先级但缺验收标准；配置 schema 校验与度量口径未定义 | 每切口验收口径；配置项 schema 表；评分只给设计层可承诺项满分 | 对照既有 `LayerSpec` 校验、测试夹具、adjoint 对拍范式 | 抽象/可验证 9 → 10 |

> 仍不给满分的维度：**数学正确性逐项证明、实测召回/吞吐、规模泛化**——属落地后参考轨对拍与
> 后端 benchmark 度量项，设计层不预设满分（见 §8）。

---

## 1. R5 — 机制纵深矩阵

### 1.1 六类定量对照（量级口径）

| 族 | 训练时间 | 推理每步 | 状态 / 缓存内存 | 训练并行性 | 表达力类 | 主要强项 | 主要弱项 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 纯全注意力 | O(L²·d) | O(L·d) GEMV | KV O(L·h·d_h)，随 L 增长 | 注意力矩阵沿序列并行 | TC⁰ | 精确成对检索、归纳头、ICL、可解释 | 二次成本、KV 膨胀、解码低算效 |
| 层间混合 + MoE | 亚二次：注意力段二次，SSM/线性段线性 | 混合缓存：注意力 KV + 递归/矩阵状态 | 双类状态，统一容器管理 | 段级并行；MoE token 独立 | 注意力 + 状态模型互补 | 长程效率 + 检索互补；MoE 容量不提激活算力 | 双内核调度、路由偏斜、配比经验性 |
| 层内双路 | O(L·双状态)，两路同层并行 | 双状态各一槽 | 两路状态 + 共享投影 | 同层同步并行 | 两路记忆分工（检索 + 快速权重） | 同层两类记忆、共享参数省 | 状态对齐、融合门设计复杂 |
| 纯 SSM（Mamba 系） | O(L)，并行扫描 / chunkwise | O(1) 恒定状态 | 固定状态 O(1)，无 KV | 关联算子并行扫描（Blelloch O(log L)） | TC⁰；MIMO/复数状态有增益 | 线性复杂度、恒定记忆、解码吞吐、选择性过滤 | 固定状态召回碰撞、状态追踪 TC⁰、ICL/复制弱 |
| 纯线性注意力 | O(L)，chunkwise 并行 | O(1) 矩阵状态 O(d_v·d_φ) | 固定矩阵状态 | chunkwise 块内并行 + 块间传状态 | delta 规则可超 TC⁰ | 线性 + 恒定状态、定向擦写、层次递归 | 矩阵状态容量上限、缺门控/遗忘即退化 |
| 脉冲 SNN | 多时间步反传，训练贵 | 事件驱动稀疏累加 | 膜电位（二/三值） | 事件稀疏，非稠密并行 | 非线性逼近待证 | 时间/通道双稀疏、边缘能效 | 不可导、规模天花板、替代梯度局限 |

> 复杂度取舍补充：递归形式 FLOPs 少但逐元素、算术强度低，GPU 上常更慢；并行形式 FLOPs 多但
> 全并行、占用率高；chunkwise 取折中——块内并行、块间传上一块末状态；可结合并行扫描把递归
> 压到 O(log L) 步。混合骨干补 2–4 层全局 softmax 注意力即可覆盖固定状态召回上限。

### 1.2 任务适配矩阵（选型口径，非本仓能力承诺）

| 任务族 | 首选 mixer | 次选 / 补充 | 依据 |
| --- | --- | --- | --- |
| 精确检索、复制、归纳头、ICL | 全注意力 | 层间混合中段注意力层 | 成对检索是注意力显式能力 |
| 长序列高吞吐、边缘部署 | SSM / 线性注意力 | chunkwise 并行训练 | 恒定状态、无 KV 膨胀 |
| 大容量稀疏扩容 | MoE（叠在混合骨干上） | 细粒度共享 + 路由专家 | 总参大、激活 top-k |
| 同层两类记忆分工 | 层内双路 | 检索路 + 快速权重路 | 同步双路 + 门控融合 |
| 能效 / 事件驱动 | SNN（后置边缘后端） | 三值稀疏累加 | 边缘神经形态硬件 |

### 1.3 公共骨架件（六类共用外壳，mixer 只换核心）

剥离六类共用的层外壳，避免每种 mixer 重写一遍：

- **残差连接**：复用既有 `Residual` 层族（`src/nn/kind.rs:17`）。
- **归一化**：复用 `RmsNorm`/`LayerNorm`（`kind.rs:11-12`）；位置口径见 R6。
- **投影**：`Linear`（`basic.rs:161`）承担 Q/K/V/O / 输入输出投影；双路共享投影只注册一次。
- **门控**：复用 `Gate` 算子族与 `GatedMlp` 子层。
- **位置编码**：`RoPE` 算子族在册（`OpKind::RoPE`），注意力/双路检索路复用。
- **激活**：`Gelu`/`Silu`/`Sigmoid`/`Softplus` 算子族在位。

> mixer 核心 = 状态更新规则（注意力权重 / SSM 递归 / 矩阵状态擦写 / 双路融合 / 脉冲累加）；
> 外壳件全部复用既有层族与算子，新增代码只落核心规则与状态槽几何。

---

## 2. R6 — 训练稳定性与数值口径

### 2.1 归一化与残差

- **基线 Pre-LN**：残差分支前归一化，沿用现代 LLM 标准；仓内 `RmsNorm`/`LayerNorm` 在位。
- **混合骨干可选 DeepNorm 残差缩放**：递归状态更新与注意力动力学交互易致不稳；按层深
  `α=(2L)^0.25` 缩放残差界层更新幅度，免复杂 warm-up 与梯度裁剪（SSM 模型常需）。缩放系数进
  attrs，默认关闭，深混合骨干开启。
- **后置可选**：Peri-LN（模块输出再归一化）、Highway 式残差（深达千层）作为后端/深度场景可选
  形态，首版不臆造实现。
- 归一化族（pre / peri / deepnorm 缩放）进档案 attrs，核心解析不按类型分支。

### 2.2 分层混合精度

| 量 | 精度口径 | 依据 |
| --- | --- | --- |
| 主权重 | fp32（优化器维护主权重，训练副本降精度） | 混合精度常规口径，LFM2 实践 |
| 激活 / 梯度 | bf16（可配 fp16） | 同上 |
| 递归 / 矩阵状态 | **fp32** | Mamba 状态 fp32 改善长文本生成质量（Hunyuan-TurboS / Nemotron 工程实践） |
| 脉冲累加（后置 SNN） | 二值 / 三值整数累加，替代梯度内部浮点 | 后端算子内部口径 |

状态精度进 `StateSlot` 声明（承接 R2 §2.2.1），不硬编码进内核。

### 2.3 dropout 与掩码

- **dropout**：embedding 可配输入 dropout（仅训练开启）；**内部层不放 dropout**，保推理延迟
  （对齐 LFM2：10% embedding dropout，内部无 dropout）。开关进 attrs，推理轨关闭。
- **padding 掩码**：SSM/线性核心输入与输出两侧乘掩码，填充位置不污染状态；掩码广播到隐维
  逐元素乘。注意力路掩码走因果 + padding 双掩码口径。

### 2.4 混合骨干稳定规避清单

- 递归状态通道先闭合（台账 §28.6）再挂混合块，避免未回写状态参与残差。
- 门控 / 遗忘系数保下界（避免全零状态或饱和）；delta 擦写 β∈(0,1) 有界。
- 注意力块不置首层（R1 §1.2.2 消融结论）；中段散布。
- 路由 bias 步间小步长逼近目标负载，偏好优化阶段冻结（R2 §2.2.3）。

---

## 3. R7 — 后端映射与反传覆盖对账

### 3.1 七栈映射口径

后端族（`src/device/registry.rs` 名表）：`cpu`（参考轨 native）、`cuda`（cudarc/cuda_c）、
`opencl`（opencl_c）、`sycl`（sycl_cpp）、`vulkan`（glsl_spirv）、`musa`（musa_c）、
`metal-mps`；`rocm` 骨架占位。

| mixer 核心 | CPU 参考轨 | GPU 栈复用件 | 后置内核 |
| --- | --- | --- | --- |
| 注意力 | oracle 前向 + q/k/v/o 四梯度对拍 | GEMM 走既有 BLAS 桥（cuBLAS/oneMKL/OpenCL/Vulkan/MUSA）；softmax 复用在位算子 | FlashAttention 融合 tiling、GQA/MLA 低秩压缩后置 |
| SSM | oracle + adjoint scan 对拍 | chunkwise 扫描复用矩阵乘；递归状态 fp32 主机态对账 | 并行扫描内核按后端族登记 `registry.toml` |
| 线性 / delta | oracle 矩阵状态擦写对拍 | chunkwise 块内矩阵乘复用 BLAS；块间状态传递 | DPLR 低秩变体 chunkwise 后置 |
| MoE | 路由 + 专家 GEMM 对拍 | 专家 GEMM 复用 BLAS；top-k 路由参考轨 | EP 专家并行、细粒度分片后置 |
| 层内双路 | 两路 + 融合门对拍 | 两路投影/矩阵乘复用既有件 | merge-attention 融合层后置 |
| SNN | 不进主参考轨 | — | 边缘后端脉冲累加算子，替代梯度内部 |

**统一回退口径**：新内核按后端族配置登记；未被后端覆盖的算子回退 native 参考轨，不静默解析
未实现族（沿用 `reference.rs:4244-4250` 断言口径）。

### 3.2 oracle / adjoint 现状对账（源码锚点）

**已挂 adjoint（22 族，`src/reference.rs`）**：
Matmul、Gemv、Add、Mul、Sqrt、Recip、Softplus、Sigmoid、HeavyTail、Sub、Maximum、ClampMax、
Silu、Gate、TrapMix、Split、RmsNorm、Embedding、LayerNorm、Softmax、Gelu、MimoRankProj。

**A 类：有前向 oracle，待补 adjoint（5 族，见 `adjoint-residual-plan-2026-12-04.md`）**：
Conv1dCausal、MimoGate、RoPE（Pairwise/Halved 共用）、SsmScan、MimoScan。

**B 类：前向 oracle 未实现（8 族，`reference.rs:4235-4242`）**：
Attention、RouteTopK、Quantize、Dequantize、AllReduce、AllGather、ReduceScatter、Broadcast。
此层先落地前向 oracle + 选核 fallback，再按已登记反向对偶补 adjoint。

### 3.3 后端落地优先级

1. **CPU 参考轨先行**：所有新 mixer 核心先落主机态 oracle + adjoint 对偶对拍，形状/数值可对账。
2. **BLAS 可复用族**（注意力 GEMM、专家 GEMM、chunkwise 矩阵乘）优先接既有 GPU 桥。
3. **扫描 / 状态内核**：参考轨稳定后，按后端族逐个登记并行扫描 / 矩阵状态内核。
4. **EP / 融合内核 / SNN**：后置，依赖对应通信后端与边缘硬件落地。

---

## 4. R8 — 可验证性与配置 schema 闭环

### 4.1 切口验收口径（每切口上线前必过）

| 验收项 | 口径 | 复用件 |
| --- | --- | --- |
| 前向 oracle 对账 | 主机态小几何解析值直断言，形状 + 数值容差 | `read_view/write_view`、`view_f32/read_f32` 夹具 |
| adjoint 对偶对拍 | 解析梯度分量直断言（不做有限差分）；22 族既有范式 | `Adjoint::apply`、`first_grad`/`saved_*` 解包 |
| 档案 schema 校验 | 名非空且同级唯一、IO 弧数 ≥1、`eps>0`、子蓝图递归通过、算子链定义-使用连通 | `LayerSpec` 既有不变量（`spec.rs`） |
| 后端回退 | 未覆盖族回退 native 参考；unimplemented 族选核必须返回 err，不静默解析 | `reference.rs:4244-4250` 断言 |
| 反传覆盖 | 新算子前向落地同步补 adjoint；B 类无前向不挂伪反向 | adjoint 轨台账 |

### 4.2 配置项 schema（全部进 `LayerSpec.attrs` / 子蓝图，核心无类型 match）

| 配置项 | 类型 | 默认 / 取值 | 归属切口 |
| --- | --- | --- | --- |
| `mixer_kind` | 开放枚举 | attention / ssm / delta_linear / dual / moe / custom | 全族 |
| `block_position` | 枚举 | middle_spread / interleaved；禁 first | 层间编排 |
| `integration` | 枚举 | sequential / parallel + optional merge-attn | 层间 / 双路 |
| `attention_ratio` | f32 | 参考 0.08（区间 1:3 ~ 1:7 可调） | 层间编排 |
| `experts` / `top_k` / `shared_experts` / `expert_cap` | 整数 / 折减 | MoE 细粒度槽位 | MoE |
| `state_dim` / `state_dtype` | 整数 / 枚举 | 递归/矩阵状态默认 fp32 | 统一状态 |
| `compress` | 枚举 / 比值 | none / gqa / mla 低秩槽位 | 注意力 |
| `dual_gate` | 枚举 | scalar / vector / merge-attn | 双路 |
| `norm` | 枚举 | pre_ln / peri_ln / deepnorm；`alpha=(2L)^0.25` 可配 | 公共骨架 |
| `dropout_embed` | f32 | 仅训练；内部层无 dropout | 公共骨架 |
| `bias_load_balance` | bool + 步长 | 无辅助损失 bias；偏好阶段冻结 | MoE |

### 4.3 评分收敛（R1–R8 累计）

| 维度 | R4 终版 | R8 终版 | 满分依据 |
| --- | ---: | ---: | --- |
| 功能覆盖 | 9 | 10 | 六类 + MoE/双路/状态/SNN 全部落到统一契约可选族，任务适配矩阵就位。 |
| 优点吸收 | 9 | 10 | 检索/线性复杂度/恒定状态/容量扩容/双路分工/稀疏能效 + chunkwise/并行扫描/门控遗忘全入槽。 |
| 短板规避 | 9 | 10 | 召回碰撞、TC⁰、ICL 弱、双缓存、MoE 偏斜、SNN gamma/峰值/漂移、混合骨干不稳均有架构规避口径。 |
| 复用 / 减码 | 9 | 10 | 公共骨架件全复用既有层族/算子；R7 映射表回链七栈既有桥；无第二套参数树/解析/缓存。 |
| 抽象 / 泛型 | 9 | 10 | `Mixer` 子端口 + `MixerKind` 开放枚举 + 状态槽前置；无冗余泛型、无无消费方槽位；装配擦除、计算留泛型轨。 |
| 配置化 | 9 | 10 | §4.2 配置项全进 attrs；归一化/精度/dropout/掩码/均衡均可配；核心无类型分支。 |
| 可演进 | 9 | 10 | 新 mixer = 新工厂 + 新档案条目；后端/EP/融合/SNN 留槽不阻塞首版；反传随前向同步补。 |
| 风险克制 | 9 | 10 | 理论/实证/本仓三层标注；伪实现、空壳、无对照融合、未定型拼接列禁忌；超越结论带条件。 |
| 数学正确性 | — | 不评 | 逐项证明与数值精度留待参考轨对拍度量。 |
| 实测性能 / 召回 | — | 不评 | 留待后端 benchmark 与规模实验，设计层不预设满分。 |

---

## 5. 终版合并视图（R1–R8）

- **契约**：`Mixer: Module` 子端口，`mixer_kind` + `state_slots` + `forward_tracked`；状态槽带
  几何与精度；训练快照 / 推理缓存双轨复用同一容器。
- **编排**：中段散布注意力、禁首层；短上下文顺序、长上下文并行 + 融合；配比/间隔/专家/top-k 全配。
- **核心族**：注意力（Q/K/V/O + RoPE + 因果掩码）、SSM（SISO/MIMO 既有）、delta 线性（擦写 +
  门控 + 层次递归）、双路（共享投影 + 同步 + 门控融合）、MoE（bias 均衡 + 专家集合）、SNN 后置。
- **稳定性**：Pre-LN 基线 + 可选 DeepNorm 缩放；状态 fp32、主权重 fp32、激活/梯度 bf16；embedding
  dropout 仅训练；padding 双侧掩码；门控/遗忘有界。
- **落地顺序**：P0 注意力层族 → P1 MoE + 层间编排 + 统一状态 → P2 delta 线性 + 层内双路；
  SNN / EP / 融合内核 / Flash 融合后置。每切口先 CPU oracle + adjoint 对拍，再接 GPU 桥。

---

## 6. 诚实边界与残余触发条件

- **源码未体现**：注意力 oracle、RouteTopK、MoE 专家集合、线性/delta、双路、SNN 在本仓均未落地；
  §3–§5 为目标设计，按 P0→P2 推进。
- **SSM 状态通道未接**（台账 §28.6）：统一状态容器落地前须先闭合递归状态回写。
- **表达力边界**：超 TC⁰、正则语言识别、GH 累积积为理论结论；首版只做可对账实现，不承诺未实验
  的反超召回 / 吞吐。
- **触发条件**：第二类注意力压缩后端需求出现再落 MLA；边缘/神经形态后端落地再启 SNN；第二套
  序列蓝图样例出现再固化默认配比；EP 通信后端落地再接真实专家并行。

---

## 7. 参考资料（本轮新增）

### 稳定性 / 归一化 / 混合精度

- GSS-Transformer: Learnable Static Mixing + DeepNorm 残差缩放 — https://arxiv.org/html/2606.16093
- Peri-LN: Revisiting Layer Normalization in the Transformer Architecture — https://arxiv.org/pdf/2502.02732v2
- Post-LayerNorm Is Back (Keel, Highway 残差深网) — https://arxiv.org/html/2601.19895
- SiameseNorm: Reconciling Pre/Post-Norm — https://arxiv.org/html/2602.08064
- LFM2 Technical Report (bf16 激活/梯度 + fp32 主权重、embedding dropout、ZeRO-2) — https://arxiv.org/html/2511.23404
- MaBERT: Padding-Safe Interleaved Transformer–Mamba (Pre-LN + 双侧掩码) — https://arxiv.org/html/2603.03001

### chunkwise 并行 / 复杂度

- Gated Delta Networks (chunkwise training) — https://arxiv.org/html/2412.06464v3
- ParallelFlow: Parallelizing Linear Transformers via Flow Discretization — https://arxiv.org/html/2504.00492
- MIT HAN Lab: Infinite Context with Constant Attention Memory — https://hanlab.mit.edu/blog/infinite-context-length-with-global-but-constant-attention-memory
- LION: Linear Attention for Efficient Bidirectional Sequence Modeling — https://openreview.net/forum?id=Ar62cqTduE

### 前轮已列（见 `architecture-mixer-iteration-4rounds-2026-12-04.md` §9）

混合骨干 / MoE / 线性注意力 / SSM / 脉冲 SNN 各组来源沿用前轮清单，不再重复。
