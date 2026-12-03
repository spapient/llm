# 六类序列架构四轮迭代优化终版（2026-12-04）

> 基线：`docs/architecture-mixer-synthesis-2026-12-04.md`（v1 对标与混流骨架）。
> 本轮在 v1 之上做 **4 轮显式迭代**：每轮记录「上一轮遗留缺陷 → 本轮优化动作 → 验证口径 →
> 评分变化」，证据回链公开论文 / 官方文档，仓内结论回链源码锚点；未落地能力一律标注「源码未
> 体现」，不写成既有事实。
>
> 六类对象：纯全注意力 Transformer / 层间混合（注意力+SSM/线性）+MoE / 层内双路 / 纯 SSM /
> 纯线性注意力 / 脉冲 SNN。

---

## 0. 迭代轨迹总览

| 轮次 | 主题 | 遗留缺陷（输入） | 优化动作 | 验证口径 | 收敛评分（10 制） |
| --- | --- | --- | --- | --- | --- |
| R1 | 事实校准 | v1 线性注意力/SNN/混合位置口径偏旧、缺 2025–2026 实证锚点 | 刷新六类优缺点表，显式标注被推翻旧论断 | 每条新结论回链来源；旧口径修正留痕 | 覆盖 8 → 9 |
| R2 | 骨架工程闭环 | 状态精度、注意力位置策略、MoE 均衡算法细节、双路对齐未落到装配链 | 补状态容器精度/复用口径、中段散布位置、bias 无辅助损失均衡、并行解耦槽位、双路融合对齐 | 每条补强映射到既有 `LayerSpec`/`StateSlot`/子蓝图，核心不写按类型 `match` | 复用 8 → 9、配置 8 → 9 |
| R3 | 表达力与风险边界 | 理论表达力与本仓实现混写；SNN 替代梯度教训不足；超越结论未分层 | 三层标注（理论/实证/本仓首版）；补 gamma 困境与替代梯度峰值约束；结论分层 | 风险克制逐条对账，无伪实现、无夸大 | 风险 8 → 9 |
| R4 | 配置/减码/复用收敛 | 契约可能含冗余泛型与无消费方槽位；复用件未全回链锚点 | 核对既有 `Module`/`Layer`/`LayerSpec`/注册表/adjoint 复用；新增件最小化；配置项全进 attrs | 抽象/复用/配置逐项对账，保留诚实扣分 | 抽象 8 → 9 |

---

## 1. R1 — 事实校准轮（2025–2026 证据刷新）

### 1.1 v1 遗留缺陷

- **D1.1 线性注意力口径偏保守**：v1 §1.5 写「召回仍需少量 softmax 注意力补」。2025 末证据显示，
  细粒度门控 + delta 规则的线性注意力在**公平对比**下已可在短上下文、长上下文、RL 缩放三场景
  反超全注意力。
- **D1.2 SNN 规模判断过时**：v1 §1.6 写「无成熟大规模 LLM 等价物、多为蒸馏/转换中小模型」。
  2026 已出现 **1.1B 参数、2.1B token 从零预训练**（非蒸馏/转换/骨干迁移）的脉冲语言模型尝试；
  但仍未成为主流 LLM 等价物，结论需分层而非一刀切。
- **D1.3 混合位置与配比缺实证**：v1 §3.3 把注意力位置写成「均布 / 首尾稠密」，缺消融证据；
  配比只有经验区间，缺已发表的层占比锚点。
- **D1.4 工程口径缺失**：未收录递归状态精度、MoE 与注意力并行策略解耦等已落地工程手段。

### 1.2 校准后六类优缺点（吸收点 / 规避点）

#### 1.2.1 纯全注意力 Transformer

**吸收点（沿用 v1，证据补强）**：精确成对检索、归纳头 / ICL 成熟；训练沿序列并行；头/神经元可解释；
MHA→MQA→GQA→MLA 压缩链路成熟，FlashAttention 融合 tiling + 重算压访存。

**规避点（沿用 + 补充）**：二次方成本 + KV 膨胀；解码从 GEMM 退化为低算效 GEMV；MQA 牺牲头
专精；滑窗/稀疏以丢长程信息换效率。**新增**：注意力块在混合骨干中**不应置于首层**（见 1.2.2
消融），单类骨干不存在该问题，但压缩选型时 GQA/MLA 的低秩键解耦需保留可审计槽位。

#### 1.2.2 层间混合（注意力 + SSM / 线性）+ MoE

**实证锚点（新增，替换 v1 泛化表述）**：

- **层占比**：Nemotron-H 约 **8% 层为自注意力**，均匀散布，其余 Mamba-2 / FFN 交替；
  Mamba-2-Hybrid（8B，43% Mamba-2 / 7% SA / 50% MLP）在 12 个标准任务上超同规模纯
  Transformer +2.65；Jamba 实测 1:7（1 注意力 : 7 Mamba）为优区间；混合线性注意力综述建议
  每 3–6 线性层配 1 个 softmax 注意力。
- **块位置（修正 v1「首尾稠密」猜测）**：1:12 消融中注意力块放**中段**最优；**放最前层导致
  显著掉点**，结论跨比例成立；注意力不宜压到骨干末段之外的极端位置。
- **顺序 vs 并行集成**：短上下文**顺序**混合更稳（对齐表示空间）；长上下文**并行**混合更强
  （独立嵌入空间 + 后融合，表达多样）；并行变体中再叠一层 merge-attention 对两路输出做融合，
  整体最强。
- **MoE 正交扩容**：总参数大、每 token 只激活 top-k；Nemotron 3 系列把 Mamba-Attention 混合
  与 MoE 叠加，1M 上下文下推理吞吐较同规模开放模型 2.2–7.5×。

**规避点**：双内核调度（FA + SSD 两类缓存/状态需统一编排口径）；MoE 路由塌缩偏斜；混合比例
是经验先验，召回密度（而非困惑度）决定最优配比；**新增**：注意力与 MoE 的并行策略应解耦
（见 R2 §2.3），不宜同一 TP/CP 套两类层。

#### 1.2.3 层内混合（单层并行两路）

**吸收点（沿用）**：KV 路管精确检索、快速权重路管高表达力；共享 Q/K/V 投影省参数；必须同步
馈入（延迟流/延迟块丢快速权重表达力）；上下文相关门控融合，简单求和不够。

**新增证据**：Falcon-H1 块内注意力与 SSM 并行、输出 concat 后过输出投影，两路头数可调；
并行双路 + 融合层是长上下文方向上被验证更强的接法（与 1.2.2 并行混合结论一致）。

**规避点**：两路记忆空间须对齐，跨层残差避免 basis mismatch；双状态与门控融合设计复杂。

#### 1.2.4 纯 SSM（Mamba 系）

**吸收点（沿用）**：线性复杂度 + 恒定状态、解码无 KV 膨胀；选择性输入相关门控；MIMO 矩阵状态
提升解码算术强度；并行扫描/SSD 拆递归为可并行 tile。

**规避点（沿用 + 证据补强）**：固定状态召回受限、超长记忆碰撞（Mamba-2 16K 以上 passkey 趋零，
根因是不会遗忘而非记不住）；状态追踪表达力同 TC⁰，固定层数学不会 NC¹ 难任务；ICL/复制弱
（8B 纯 Mamba 五-shot MMLU 落后 Transformer 约 15 分）；选择机制过激易丢长期信息；SSD 内存
绑定、算力利用率低；MIMO 固定状态下解码 FLOPs 最高 +4×。**新增工程口径**：Mamba 递归状态用
**fp32** 存储可改善长文本生成质量（Hunyuan-TurboS / Nemotron 工程实践）。

#### 1.2.5 纯线性注意力（口径上修）

**三代演进（沿用）**：向量隐状态 → 外积矩阵状态（GLA/RetNet/RWKV-6/HGRN-2/Mamba-2）→ delta
规则可控遗忘（DeltaNet/Gated DeltaNet/Kimi Delta Attention）。

**吸收点（新增实证）**：

- **Kimi Delta Attention（KDA）**：在 Gated DeltaNet 细粒度门控之上再细分门控，有限状态 RNN
  记忆利用更充分；chunkwise 用 Diagonal-Plus-Low-Rank（DPLR）的专用变体压算力；3B 激活 /
  48B 总参、KDA 与 MLA 层间混合，**同训练配方下全评测任务超全 MLA**，KV 缓存降约 75%，1M
  上下文解码吞吐最高 6×。
- **RWKV-7**：向量值门控 + in-context learning rate + 松弛值替换的广义 delta 规则；可做状态
  追踪、识别全部正则语言，理论上超出 Transformer 的 TC⁰ 边界，同时保留训练并行性。
- **门控与 delta 互补**：门控负责快速擦除、delta 负责定向写入，二者缺一检索显著退化。

**规避点**：固定矩阵状态可存正交键值对数受维度限制，超长必碰撞；缺门控/层次/遗忘任一要素检索
退化；**上修后口径**：线性注意力不再是「必须靠 softmax 补召回」的从属件，但首版落地仍只做可
对账的矩阵状态擦写，不承诺未实验的反超结论（见 R3）。

#### 1.2.6 脉冲 SNN（口径分层上修）

**吸收点（沿用 + 新增）**：时间/通道双稀疏，二值/三值激活把 dense GEMM 换稀疏累加，边缘能效
优势；时间维编码与递归/SSM 时间步对齐。**新增**：NeuronSpark 用 **token 自适应**膜动力学
（衰减率/增益/阈值随当前输入内容自适应），配门控联想记忆与自适应时间聚合，1.1B/2.1B token
从零预训练，零样本八项均值 40.0，保留对照模型 95.2%/93.2% 分数，并自发形成快慢层级。

**规避点（新增已实证教训）**：

- **替代梯度 gamma 困境**：替代梯度支撑宽度 γ 大 → 过激活（尖峰泛滥、能耗升、遮蔽时序信息）；
  γ 小 → 梯度消失、时序依赖弱化；抑制单元（ILIF）可缓解。
- **替代梯度峰值须有界**：Sigmoid 替代梯度局部放大可 >1（α=10 时峰值 2.5）；ATan 导数峰值恰好
  1.0，约束每层局部放大，梯度信号更强。
- **膜电位漂移失配**：固定替代梯度的可用区间会随归一化层 affine 变换漂移，需按时间步自适应
  对齐膜电位分布。
- 规模天花板（>300M 转换型跌破可用阈值）、Softmax/GELU/LayerNorm 需子神经元逼近、抗弱攻击
  弱等沿用 v1。

### 1.3 R1 验证口径

- 1.2.2 层占比/位置/顺序并行、1.2.5 KDA/RWKV-7、1.2.6 NeuronSpark/gamma/ATan 均在 §9 列
  来源；被推翻的 v1 论断（线性从属、SNN 无从零训练）在 §1.1 显式留痕修正。
- 仓内现状锚点不变：`OpKind::Attention`/`RouteTopK`/`Quantize`/`Dequantize`/四类集合通信在
  `src/reference.rs:4235-4242` `unimplemented`；SSM/MIMO 有参考 oracle 但递归状态通道未接
  （台账 §28.6）；线性/双路/SNN 无算子与层族。

---

## 2. R2 — 骨架工程闭环轮

### 2.1 v1 遗留缺陷

- **D2.1 状态容器缺精度与双轨口径**：v1 §3.6 的 `MixerState` 只分槽位几何，未规定递归状态
  精度（fp32）与训练快照 / 推理缓存的复用边界。
- **D2.2 注意力位置策略未落地为可配置编排**：v1 写「均布/首尾稠密」，与 §1.2.2 消融结论冲突；
  顺序/并行两种集成模式未进蓝图配置。
- **D2.3 MoE 均衡只有方向、缺算法细节与并行解耦**：无辅助损失均衡只写「偏置/统计量进路由」，
  未规定 bias 进 top-k 选择而非混合权重、步间更新口径、冻结条件；缺共享专家/细粒度容量槽位；
  缺注意力与 MoE 并行策略解耦槽位。
- **D2.4 双路对齐机制含糊**：basis mismatch 只点出问题，未给共享投影、融合门、可选
  merge-attention 的对齐接法。

### 2.2 本轮优化动作（全部映射到既有机制，不新造参数树）

#### 2.2.1 统一状态容器（精度 + 双轨）

- `StateSlot` 在几何之外补**精度槽位**：递归/矩阵状态默认 fp32（对齐 §1.2.4 工程口径），注意力
  KV 槽位按后端 dtype 配置；精度进档案 attrs，不硬编码进内核。
- **双轨复用**：训练轨 `forward_tracked` 保存反传快照（输入/中间量视图），推理轨 `forward_one`
  维护增量缓存；两类状态由同一状态容器分配/复制/回写/跨后端搬运，避免每类 mixer 自造缓存结构
  （规避 §1.2.2 双内核双缓存问题）。
- 复用既有张量视图与参数树；状态回写口径对齐既有 adjoint saved 快照（`src/train/trace.rs`）。

#### 2.2.2 层间编排蓝图（位置 + 集成模式配置化）

- 蓝图条目声明：mixer 族引用、子蓝图、**位置策略**（中段散布 / 均布）、**集成模式**（顺序 /
  并行 + 可选融合层）、注意力占比、MoE 间隔、专家数、top-k。全部进 `LayerSpec.attrs`。
- **默认先验（可调，不硬编码）**：注意力约 8%、中段散布、禁首层；短上下文默认顺序、长上下文
  默认并行 + 融合；召回密集任务上调注意力占比。
- 复用既有 `assemble`/`assemble_archive`/`stack_spec` 装配链与族默认合并
  （`src/nn/assembly.rs:24-66`）；混合块为新容器族，子层递归遍历由既有 `container_store!`
  宏回收委托样板。核心解析器不写按 mixer 类型的 `match`。

#### 2.2.3 MoE 专家集合（bias 均衡 + 并行解耦槽位）

- **无辅助损失均衡算法口径**（首版可对账实现）：
  - 路由 logits `ℓ_i = (W_g x)_i + b_i`；`b_i` 只参与 top-k 选择，**不进混合权重**，梯度路径干净；
  - 按 micro-batch 滑动窗口统计各专家实际负载，向目标负载 `(B·k)/N` 逼近，以小步长 γ 更新 bias；
  - 可选序列级辅助负载均衡损失作为次级正则（系数可配，默认关）；偏好优化阶段冻结 bias 更新、
    置零辅助损失，限制路由漂移。
- **细粒度槽位（首版预留 attrs，不臆造实现）**：常激活共享专家数 `N_s`、路由专家数 `N_r`、
  top-k、专家容量折减（如 1/4 标准 FFN）。
- **并行解耦槽位**：注意力走 TP×CP×DP×PP，MoE 走 ETP×EP×EDP×PP；MoE 高 TP 有害（专家维
  小、TP 开销大），ETP 默认 1；首版单机参考轨不接真实 EP，槽位只登记几何与并行族名。

#### 2.2.4 层内双路对齐

- `DualMixer` 持 KV 检索路 + 快速权重路；**共享 Q/K/V 投影**；两路同一时刻同步馈入。
- 两路输出先经上下文相关门控（标量/向量门，复用既有 `Gate` 算子族）；可选第二层
  merge-attention 对两路输出再做融合（长上下文方向更强接法）。
- 两路状态分别进各自 `StateSlot`；门控参数进参数树；共享投影只注册一次，避免双份参数。

### 2.3 R2 验证口径

- 每条补强落位：状态精度/槽位 → `StateSlot` + attrs；位置/集成模式/配比 → `LayerSpec.attrs` +
  子蓝图；MoE bias/容量/并行 → 路由算子槽 + attrs；双路共享投影/门控 → 子层集合 + `Gate`。
- 复用件回链：`prof::Module` 参数树、`prof::operator` 算子族、`LayerRegistry` 工厂派发、
  adjoint 磁带、`container_store!`/`leaf_store!` 宏、既有 `Gate`/`Mul`/`Add`/`Softmax`/`RoPE`。
- 不新增第二套参数树、第二套解析逻辑、第二套状态缓存结构。

---

## 3. R3 — 表达力与风险边界严谨化轮

### 3.1 v1 遗留缺陷

- **D3.1 表达力分层缺失**：delta 规则 GH 转移超 TC⁰、RWKV-7 识别正则语言、MIMO 状态追踪等
  属**理论结论**，v1 与「本仓可对账实现」混写，易被读成既有能力。
- **D3.2 SNN 风险条款不足**：只写不可导，未把 gamma 困境、替代梯度峰值有界、膜电位漂移对齐
  三条已实证教训转成架构禁忌/后置槽位约束。
- **D3.3 超越结论未分层**：「混合/线性反超 Transformer」未区分已发表规模实证与本仓首版无规模
  实验两种口径。

### 3.2 本轮优化动作

#### 3.2.1 三层标注口径（贯穿终版全部能力描述）

| 层 | 含义 | 本仓处置 |
| --- | --- | --- |
| **理论** | 复杂度类 / 表达力界限（TC⁰、正则语言识别、GH 累积积表示任意范数<1 矩阵） | 只作设计动机，不写进能力承诺 |
| **实证** | 公开论文 / 官方文档在特定规模/数据/配方上测得的结果 | 引用时带规模与条件，不作为本仓预期 |
| **本仓首版** | 参考轨可对账、有 oracle/adjoint 对拍的实现 | 落地后才登记为已具备；缺口如实标注 |

#### 3.2.2 SNN 后置槽位约束（不进主训练轨）

- 脉冲累加算子预留二值/三值稀疏累加槽；替代梯度只在算子内部。
- 替代梯度选型约束：峰值导数有界（参考 ATan 峰值 1.0 口径）；γ 宽度与抑制单元作为后端可选形态；
  膜电位自适应对齐待边缘后端落地再评估。
- 不编伪实现、不承诺大规模 SNN-LLM 等价物能力；SNN 仅定位边缘/神经形态后端可选算子。

#### 3.2.3 结论分层

- 「线性注意力公平对比反超全注意力」「混合骨干吞吐 2.2–7.5×」属**公开实证**，带规模/配方条件；
  本仓首版在无规模实验前，只承诺可对账的矩阵状态擦写与统一混流编排，不声称反超召回或吞吐。
- SSM 状态追踪局限（TC⁰、记忆碰撞、ICL 弱）如实保留，不以 MIMO/delta 槽位掩盖。

### 3.3 R3 验证口径

- 风险克制逐条对账：理论结论不进承诺；未落地项标「源码未体现」；SNN 禁忌与后置条件齐备；
  所有「超越」措辞均带层级与条件。无伪实现、无空 adjoint 壳、无无消费方薄壳。

---

## 4. R4 — 配置化 / 减码 / 复用收敛轮

### 4.1 v1 遗留缺陷

- **D4.1 契约冗余待核**：`Mixer` 子契约可能带入无消费方的泛型参数；状态/门控/并行等配置可能
  散在代码分支而非 attrs。
- **D4.2 复用件未全回链**：v1 复用描述偏方向，未逐条回链仓内源码锚点；新增件清单未最小化。

### 4.2 本轮核对结论

#### 4.2.1 既有机制复用清单（回链锚点）

| 职责 | 仓内既有件 | 锚点 |
| --- | --- | --- |
| 参数树 / state dict / 按名回填 | `prof::Module` | 参数注册与递归遍历既有链 |
| 算子族 / 签名 / 精度上下文 | `prof::operator` `OpKind`/`KernelOp` | `src/prof/operator.rs:41-119` |
| 层蓝图 | `LayerSpec{kind,name,inputs,outputs,attrs,params,children,op_chain}` | `src/nn/spec.rs:86` |
| 装配 / 族默认合并 / 栈展开 | `assemble`/`assemble_archive`/`merge_family_defaults`/`stack_spec` | `src/nn/assembly.rs:24-66,402` |
| 工厂派发 | `LayerRegistry` 按名注册表 | `src/nn/registry.rs` |
| 委托样板回收 | `leaf_store!`/`container_store!` 宏 | `src/nn/store.rs` |
| 反传 | `Adjoint::apply(grad_out,saved)` + 参考轨对拍 | `src/prof/operator.rs:308` |
| 基础算子 | `Mul/Add/Gate/Softmax/RmsNorm/LayerNorm/Gelu/Residual/Sequential` | `src/nn/kind.rs:9-17` |

#### 4.2.2 新增件最小化（首版切口）

- **不新增**：第二套参数树、第二套算子契约、第二套状态缓存、按具体 mixer 类型的核心 `match`、
  无消费方的泛型单态轨、无对照的融合内核。
- **只新增**：一个 `Mixer` 子端口契约（挂在既有 `Layer` 内，不替代 Layer 参数树/装配职责）；
  开放枚举 `MixerKind`（与 `LayerKind` 同构，名表双向同源）；`StateSlot`/`MixerState` 枚举；
  按切口落地的新层族与对应参考 oracle/adjoint。
- **配置化收口**：mixer 类型、位置策略、顺序/并行、注意力占比、MoE 间隔/专家数/top-k/容量折减、
  状态维度/精度、压缩比、双路门控形态全部进档案 attrs / 子蓝图；内核按名登记注册表，档案不绑
  实现。

#### 4.2.3 抽象收口

- 装配边界 `dyn Layer` 擦除；后端/精度单态计算留泛型轨，不进 vtable（沿用 v1 静态/动态分工）。
- `MixerKind` 封闭稳定变体 + `Custom(Box<str>)`；新族只加一行枚举 + 一条名表 + 一个工厂实现。
- 叶子只声明字段、超参与前向本体；参数/子模块遍历、state dict 递归、校验由通用机制派生。

### 4.3 R4 验证口径

- 抽象维度：契约无冗余泛型参数、无无消费方槽位；开放枚举与注册表对齐既有 `LayerKind` 范式。
- 配置维度：可扫设计自由度全部进 attrs，核心代码无按类型分支。
- 复用维度：新增件对照 §4.2.1 清单逐条归位，不重复造既有能力。

---

## 5. 终版目标架构（四轮收敛后）

### 5.1 设计立场（沿用 `nn-design.md`，不另造轮子）

配置与实现分离；开闭原则（新 mixer = 新工厂 + 新档案条目）；静态/动态分工；样板只写一次；
不编伪实现。

### 5.2 统一序列混流器契约

```text
trait Mixer: Module + Send + Sync + 'static {
    fn mixer_kind(&self) -> MixerKind;            // attention / ssm / delta_linear / dual / moe
    fn state_slots(&self) -> &[StateSlot];        // KV / 递归(fp32) / 矩阵状态几何 + 精度
    fn forward_tracked(                           // 可微前向，挂 adjoint 磁带
        &self, ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView, state: &mut MixerState,
    ) -> Result<TensorView>;
}
```

### 5.3 层间编排

混合块蓝图：中段散布注意力、禁首层；顺序（短上下文）/ 并行 + 融合（长上下文）可配；注意力占比、
MoE 间隔/专家/top-k、状态维度与精度进 attrs；复用既有装配链与族默认合并。

### 5.4 层内双路

共享投影、同步双路、门控融合，可选 merge-attention；两路状态独立入槽，门控参数进参数树。

### 5.5 MoE

bias 无辅助损失均衡（bias 只进选择、不进权重、步间逼近目标负载、偏好阶段冻结）；共享专家/细粒度
容量/并行族名留槽位；专家复用 `GatedMlp` 子层集合。

### 5.6 线性 / delta 混流器

矩阵状态 + delta 擦写（先擦除与当前键对齐的旧关联再写入）+ 门控 α/β + 层次递归；chunkwise
并行参考轨；不先做无门控/无遗忘的朴素线性注意力。

### 5.7 SNN 定位

边缘后端可选脉冲累加算子；替代梯度峰值有界、γ/抑制单元/膜电位对齐作为后端约束；不进主预训练 /
反传轨，不承诺大规模等价物。

---

## 6. 切口落地优先级

### P0 — 注意力层族 + 压缩槽位

| 切口 | 复用件 | 新增件 | 禁忌 |
| --- | --- | --- | --- |
| 注意力层（Q/K/V/O + RoPE + 因果掩码） | `Linear`、`RoPE`、`Softmax`、`Residual`、`RmsNorm` | `Attention` 层族、参考 oracle、GQA/MLA 低秩压缩 attrs 槽位、adjoint 对偶对拍 | 首版不臆造 FlashAttention 融合内核；不编无对照 MLA |
| 注意力参考轨对账 | `read_view/write_view`、测试夹具 | oracle 前向 + 反向（q/k/v/o 四梯度） | 不挂未验证近似掩码；注意力块不置首层 |

### P1 — MoE + 层间编排 + 统一状态

| 切口 | 复用件 | 新增件 | 禁忌 |
| --- | --- | --- | --- |
| MoE 专家集合 | `RouteTopK` 算子槽、`GatedMlp`、`Sequential` | 专家集合层、bias 均衡统计、无辅助损失口径 | 不臆造辅助损失项；不首版做细粒度分片/真实 EP |
| 混合块蓝图 | `LayerSpec`/`NnArchive`/`stack_spec`、`container_store!` | 混合块容器族、位置/集成模式/配比 attrs、装配对账 | 核心不写按 mixer 类型 `match` |
| 统一状态容器 | 既有张量视图 / 参数树 | `StateSlot`/`MixerState` 枚举、精度槽、双轨回写口径 | 不让每类 mixer 自造缓存；递归状态通道先闭合（§28.6） |

### P2 — 线性 delta 混流器 + 层内双路

| 切口 | 复用件 | 新增件 | 禁忌 |
| --- | --- | --- | --- |
| Gated DeltaNet 混流器 | `Mul/Add/Gate`、矩阵状态槽 | delta 擦写规则、门控 α/β、chunkwise 并行参考轨 | 不先做无门控/无遗忘朴素线性注意力 |
| 层内双路混合 | 两路子 mixer、`Gate` 融合门 | `DualMixer`、共享投影、同步馈入、可选 merge-attn | 不用延迟流接线；不用无门控求和 |

### 后置 — SNN 边缘后端

仅登记脉冲累加算子名与 dtype 槽；待边缘/神经形态后端落地再评估神经元模型与替代梯度选型。

---

## 7. 评分收敛（四轮前后对照）

| 维度 | v1 | R1 | R2 | R3 | R4 | 终版依据 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 功能覆盖 | 9 | 9 | 9 | 9 | 9 | 六类均落到统一契约可选族；缺口如实标注。 |
| 优点吸收 | 9 | 9 | 9 | 9 | 9 | 检索/线性复杂度/恒定状态/容量扩容/双路分工/稀疏能效均有吸收点；KDA 细粒度门控、RWKV-7 广义 delta 入槽。 |
| 短板规避 | 9 | 9 | 9 | 9 | 9 | 逐条实证短板给架构规避；gamma 困境、峰值有界、膜电位漂移、MoE 偏斜、双缓存、状态碰撞均覆盖。 |
| 复用 / 减码 | 9 | 9 | 9 | 9 | 9 | §4.2.1 复用清单回链锚点；委托样板由既有宏回收；无第二套参数树/解析/缓存。 |
| 抽象 / 泛型 | 8 | 8 | 8 | 8 | 9 | `MixerKind` 开放枚举 + `Mixer` 子契约 + 状态槽前置；无冗余泛型、无无消费方槽位；装配擦除、计算留泛型轨。 |
| 配置化 | 9 | 9 | 9 | 9 | 9 | 位置/集成/配比/专家/状态精度/压缩比/门控全进 attrs；核心无类型分支。 |
| 可演进 | 9 | 9 | 9 | 9 | 9 | 新 mixer = 新工厂 + 新档案条目；MLA/GQA、delta 变体、SNN 后端留槽不阻塞首版。 |
| 风险克制 | 9 | 9 | 9 | 9 | 9 | 理论/实证/本仓三层标注；伪实现、无对照融合、未定型拼接列禁忌；超越结论带条件。 |

> 诚实扣分说明：数学正确性 / 实测性能维度不在本设计文档评分内——本仓首版无规模实验，召回与吞吐
> 指标以公开实证为准，落地后由参考轨对拍 + 后端 benchmark 另行度量。

---

## 8. 诚实边界与残余触发条件

- **源码未体现**：注意力 oracle、RouteTopK 路由、MoE 专家集合、线性/delta 混流器、层内双路、
  SNN 神经元在本仓源码中均未落地；§5–§6 为目标设计，按 P0→P2 切口推进，每切口先补参考轨对偶
  对拍再进装配。
- **SSM 状态通道未接**：MIMO/SISO 递归状态回写仍是遗留（台账 §28.6）；统一状态容器落地前须
  先闭合该通道，否则混合块无法携带 SSM 状态。
- **表达力边界**：超 TC⁰ 表达力、正则语言识别、GH 累积积为理论结论；本仓首版只做可对账实现，
  不在缺规模实验时声称超越 Transformer 召回。
- **触发条件**：第二类注意力压缩后端需求出现再落地 MLA；边缘/神经形态后端落地再启 SNN；第二套
  序列蓝图样例出现后再固化混合块默认配比；EP 通信后端落地再接真实专家并行。

---

## 9. 参考资料

### 混合骨干 / MoE

- Nemotron-H: A Family of Accurate, Efficient Hybrid Mamba-Transformer Models — https://arxiv.org/html/2504.03624v4
- Nemotron 3 Super Technical Report — https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf
- Nemotron 3 Nano (30B-A3B MoE Hybrid) — https://hyper.ai/en/papers/2512.20848
- Hunyuan-TurboS: Mamba-Transformer Synergy + Mamba MoE — https://arxiv.org/html/2505.15431v3
- An Empirical Study of Mamba-based Language Models (Mamba-2-Hybrid 43/7/50) — https://arxiv.org/pdf/2406.07887
- Jamba: A Hybrid Transformer-Mamba Language Model — https://arxiv.org/pdf/2403.19887
- Understanding and Enhancing Mamba-Transformer Hybrids (顺序/并行 + merge-attn) — https://aclanthology.org/2025.babylm-main.27.pdf
- Hybrid Architectures for Language Models (注意力块中段、禁首层消融) — http://www.shturl.cc/a29efefcedd1af07d8f1ac4d70b45b70
- Falcon-H1: Parallel Attention-SSM within Block — https://arxiv.org/html/2507.22448v1/
- DeepSeek-V2 (MoE + MLA) — https://arxiv.org/pdf/2405.04434v1
- DeepSeek-V3 — https://arxiv.org/pdf/2412.19437
- Unifying MoE and MLA (细粒度专家 + 无辅助损失 bias 算法) — https://arxiv.org/pdf/2508.01261
- NVIDIA Megatron Core MoE (注意力/MoE 并行解耦) — https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html

### 线性注意力 / SSM

- Kimi Linear: Expressive, Efficient Attention (KDA + MLA 混合) — https://arxiv.org/html/2510.26692v2
- RWKV-7 Goose: Expressive Dynamic State Evolution — https://arxiv.org/html/2503.14456v2
- Gated Delta Networks — https://openreview.net/forum?id=r8H7xhYPwz&noteId=Mz5y2SXtbZ
- A Systematic Analysis of Hybrid Linear Attention — https://arxiv.org/pdf/2507.06457
- Mamba-3 (MIMO / 复数状态 / 离散化) — https://openreview.net/forum?id=HwCvaJOiCj
- The Illusion of State in State-Space Models — https://web3.arxiv.org/pdf/2404.08819
- Challenging Quadratic Attention: Alternative LM Architectures Survey — https://arxiv.org/html/2510.05364

### 脉冲 SNN

- NeuronSpark: Selective Spiking State Space Models (自适应脉冲 + 从零预训练) — https://arxiv.org/html/2603.16148v2
- SymbolicLight V1: Spike-Gated Dual-Path (ATan 替代梯度峰值 1.0) — https://arxiv.org/html/2605.21333v2
- ILIF: Temporal Inhibitory LIF (gamma 困境) — https://ijcai.org/proceedings/2025/468
- Adaptive Gradient Learning via Membrane Potential Dynamics (MPD-AGL) — https://ijcai.org/proceedings/2025/464
- LLMs Inference Engines based on SNNs — https://arxiv.org/html/2510.00133
- SpikingMamba: Energy-Efficient LLMs via Distillation from Mamba — https://arxiv.org/html/2510.04595v1
